"""torchvision detectors on xview_detection: single-stage SSD, SSDlite, RetinaNet (CHG-005) and two-stage
Faster R-CNN (CHG-013, delivery 2).

Same protocol as the YOLO runs: train split -> best epoch by val mAP50 (challenge metric) -> val detections.
torchvision detection models reserve label 0 for background, so class k of the challenge is label k + 1.
"""
import csv
import math
import os
import time

import cv2
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision.models import detection as tvd
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection import ssd as tv_ssd
from torchvision.models.detection.anchor_utils import AnchorGenerator, DefaultBoxGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

import det_metrics
from xview_det import CATEGORIES, DATA, clip_boxes, get_split, load_annotations

N_CLS = len(CATEGORIES)


class XviewDet(Dataset):
    def __init__(self, files, anns=None, train=False, rot90=False):
        self.files, self.anns, self.train, self.rot90 = files, anns, train, rot90

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = cv2.imread(str(DATA / f), cv2.IMREAD_COLOR)[..., ::-1]          # RGB (checked == rasterio in gpu_check)
        h, w = img.shape[:2]
        target = {}
        if self.anns is not None:
            a = self.anns[f]
            boxes, labels, _ = clip_boxes(a['boxes'], a['labels'], w, h)
            boxes = boxes.astype(np.float32)
            if self.train:
                if np.random.rand() < 0.5:
                    img = img[:, ::-1]
                    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                if np.random.rand() < 0.5:
                    img = img[::-1]
                    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
                if self.rot90:            # EXP-017: random k*90 deg (overhead imagery has no canonical orientation)
                    for _ in range(np.random.randint(4)):
                        img = np.rot90(img)                        # counter-clockwise: (x, y) -> (y, w - x)
                        boxes = np.stack([boxes[:, 1], w - boxes[:, 2], boxes[:, 3], w - boxes[:, 0]], 1)
                        h, w = w, h
            target = {'boxes': torch.from_numpy(boxes.reshape(-1, 4)), 'labels': torch.from_numpy(labels + 1).long()}
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255)
        return x, target, f


def collate(batch):
    return tuple(zip(*batch))


def build(cfg):
    a, name = cfg['tv_args'], cfg['model']
    infer = cfg['infer']
    common = dict(score_thresh=infer['conf'], nms_thresh=infer.get('iou', 0.5), detections_per_img=infer['max_det'])
    if name == 'ssd300_vgg16':
        w = tvd.SSD300_VGG16_Weights.COCO_V1 if cfg['pretrained'] else None
        bw = None if cfg['pretrained'] else torchvision.models.VGG16_Weights.IMAGENET1K_FEATURES
        model = tvd.ssd300_vgg16(weights=w, weights_backbone=bw, topk_candidates=4000, **common)
        if a.get('anchor_scales'):
            model.anchor_generator = DefaultBoxGenerator([[2], [2, 3], [2, 3], [2, 3], [2], [2]], scales=a['anchor_scales'])
        num_anchors = model.anchor_generator.num_anchors_per_location()
        in_ch = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        model.head.classification_head = tv_ssd.SSDClassificationHead(in_ch, num_anchors, N_CLS + 1)
    elif name == 'ssdlite320':
        w = tvd.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 if cfg['pretrained'] else None
        model = tvd.ssdlite320_mobilenet_v3_large(weights=w, topk_candidates=4000, **common)
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
        from functools import partial
        num_anchors = model.anchor_generator.num_anchors_per_location()
        in_ch = det_utils.retrieve_out_channels(model.backbone, (320, 320))
        norm = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head.classification_head = SSDLiteClassificationHead(in_ch, num_anchors, N_CLS + 1, norm)
    elif name == 'retinanet_r50_fpn_v2':
        w = tvd.RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 if cfg['pretrained'] else None
        bw = None if cfg['pretrained'] else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        model = tvd.retinanet_resnet50_fpn_v2(weights=w, weights_backbone=bw, topk_candidates=2000, **common)
        num_anchors = model.head.classification_head.num_anchors
        model.head.classification_head = RetinaNetClassificationHead(256, num_anchors, N_CLS + 1,
                                                                     norm_layer=lambda c: torch.nn.GroupNorm(32, c))
    elif name in ('fasterrcnn_r50_fpn_v2', 'fasterrcnn_mbv3_fpn'):
        # two-stage (CHG-013): RPN proposals -> RoIAlign -> box head. Proposals kept >= max_det: a tile has up to
        # 1029 objects and torchvision keeps only 1000 proposals at test time by default.
        kw = dict(box_score_thresh=infer['conf'], box_nms_thresh=infer.get('iou', 0.5),
                  box_detections_per_img=infer['max_det'], rpn_score_thresh=0.0,   # MobileNet builder defaults to 0.05
                  rpn_pre_nms_top_n_train=a.get('rpn_pre_train', 2000), rpn_post_nms_top_n_train=a.get('rpn_post_train', 2000),
                  rpn_pre_nms_top_n_test=a.get('rpn_pre_test', 3000), rpn_post_nms_top_n_test=a.get('rpn_post_test', 3000),
                  # EXP-015: sampled anchors (RPN) / RoIs (box head) per image; torchvision defaults 256 / 512
                  rpn_batch_size_per_image=a.get('rpn_batch', 256), box_batch_size_per_image=a.get('box_batch', 512))
        if name == 'fasterrcnn_r50_fpn_v2':
            w = tvd.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if cfg['pretrained'] else None
            bw = None if cfg['pretrained'] else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            model = tvd.fasterrcnn_resnet50_fpn_v2(weights=w, weights_backbone=bw, **kw)
        else:
            assert not a.get('anchor_sizes'), 'anchor_sizes solo para R50-FPN (MobileNet usa 5 tallas por nivel)'
            w = tvd.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if cfg['pretrained'] else None
            bw = None if cfg['pretrained'] else torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
            model = tvd.fasterrcnn_mobilenet_v3_large_fpn(weights=w, weights_backbone=bw, **kw)
        if a.get('anchor_sizes'):   # one size per FPN level, same 3 aspect ratios -> COCO RPN head weights still fit
            sizes = tuple((int(s),) for s in a['anchor_sizes'])
            assert len(sizes) == len(model.rpn.anchor_generator.sizes)
            model.rpn.anchor_generator = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, N_CLS + 1)
    else:
        raise ValueError(name)
    if a.get('min_size'):    # input resolution of GeneralizedRCNNTransform (SSD: fixed size; RetinaNet: min/max side)
        s = a['min_size']
        if name.startswith('ssd'):
            model.transform.fixed_size = (s, s)
            model.transform.min_size, model.transform.max_size = (s,), s
        else:
            model.transform.min_size, model.transform.max_size = (s,), max(s, 1333)
    return model


def _loader(files, anns, train, bs, workers, rot90=False):
    return DataLoader(XviewDet(files, anns, train, rot90), batch_size=bs, shuffle=train, num_workers=workers,
                      collate_fn=collate, pin_memory=True, persistent_workers=workers > 0, drop_last=train)


@torch.no_grad()
def _detect(model, loader, dev):
    model.eval()
    dets = {}
    for xs, _, fs in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            out = model([x.to(dev, non_blocking=True) for x in xs])
        for f, o in zip(fs, out):
            dets[f] = (o['boxes'].float().cpu().numpy().astype(np.float64), o['scores'].float().cpu().numpy().astype(np.float64),
                       o['labels'].cpu().numpy().astype(np.int64) - 1)
    return dets


@torch.no_grad()
def _val_loss(model, loader, dev):
    model.train()       # torchvision detectors only return losses in train mode; no_grad -> no update
    bn_state = [(m, m.momentum) for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m, _ in bn_state:
        m.momentum = 0.0   # do not update BN running stats with val data
    tot, n = {}, 0
    for xs, ts, _ in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            losses = model([x.to(dev) for x in xs], [{k: v.to(dev) for k, v in t.items()} for t in ts])
        for k, v in losses.items():
            tot[k] = tot.get(k, 0.0) + float(v) * len(xs)
        n += len(xs)
    for m, mom in bn_state:
        m.momentum = mom
    return {'val_' + k: v / n for k, v in tot.items()}


def train(run_id, cfg, run_dir):
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    a = cfg['tv_args']
    anns = load_annotations()
    split = get_split(anns)
    train_files = split['train'][:int(len(split['train']) * cfg['fraction'])]
    val_files = split['val'] if cfg['fraction'] >= 1 else split['val'][:max(16, int(len(split['val']) * cfg['fraction']))]
    tl = _loader(train_files, anns, True, cfg['batch'], a['workers'], a.get('rot90', False))
    vl = _loader(val_files, anns, False, cfg['batch'], a['workers'])
    model = build(cfg).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a['lr'], momentum=a['momentum'], weight_decay=a['weight_decay'])
    total = cfg['epochs'] * len(tl)
    warm = min(a['warmup_iters'], total // 4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (0.001 + 0.999 * it / warm) if it < warm
                                              else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler('cuda')
    gt = anns
    history, best, best_path = [], -1.0, run_dir / 'best.pt'
    t_start, max_s = time.time(), (a.get('max_hours') or float('inf')) * 3600   # wall-time guard (CHG-009)
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        t0, sums, n = time.time(), {}, 0
        for xs, ts, _ in tl:
            xs = [x.to(dev, non_blocking=True) for x in xs]
            ts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in ts]
            with torch.autocast('cuda', dtype=torch.float16):
                losses = model(xs, ts)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError('loss no finita en la época %d' % epoch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n += 1
        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'], 'train_time_s': round(time.time() - t0, 1)}
        row.update({'train_' + k: v / n for k, v in sums.items()})
        row['train_loss'] = sum(v / n for v in sums.values())
        row.update(_val_loss(model, vl, dev))
        row['val_loss'] = sum(v for k, v in row.items() if k.startswith('val_') and k != 'val_loss')
        # stop early if another epoch (+ its evaluation) would not fit in max_hours; the last epoch is always evaluated
        stop = (time.time() - t_start) * (epoch + 1) / epoch > max_s
        if epoch % a['eval_every'] == 0 or epoch == cfg['epochs'] or stop:
            m = det_metrics.evaluate(_detect(model, vl, dev), gt, val_files)
            row.update({'val_mAP50': m['mAP50'], 'val_mean_recall': m['mean_recall'], 'val_mean_precision': m['mean_precision']})
            if m['mAP50'] > best:
                best = m['mAP50']
                torch.save(model.state_dict(), best_path)
        history.append(row)
        print('epoch %d/%d %s' % (epoch, cfg['epochs'], {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        with open(run_dir / 'history.csv', 'w', newline='') as ofs:
            keys = sorted({k for r in history for k in r}, key=lambda k: (k != 'epoch', k))
            w = csv.DictWriter(ofs, fieldnames=keys)
            w.writeheader(); w.writerows(history)
        if stop and epoch < cfg['epochs']:
            print('max_hours=%s alcanzado: parada tras la época %d de %d' % (a.get('max_hours'), epoch, cfg['epochs']), flush=True)
            break
    return best_path, history


def predict(weights, cfg, files, views_out=None):
    """views_out (dict, TTA only): filled with {file: (boxes, scores, labels, view)} of every view BEFORE fusion,
    boxes already mapped back to the original tile (entrega 3, EXP-019/020)."""
    dev = torch.device('cuda')
    model = build(cfg)
    model.load_state_dict(torch.load(weights, map_location='cpu'))
    model.to(dev)
    loader = _loader(files, None, False, cfg['batch'], cfg['tv_args']['workers'])
    if cfg['infer'].get('augment'):
        return _detect_tta(model, loader, dev, cfg['infer'], views_out)
    return _detect(model, loader, dev)


@torch.no_grad()
def _detect_tta(model, loader, dev, infer, views_out=None):
    """IDEA-005 / CHG-016: the 8 D4 views (flips x 90 deg rotations), boxes mapped back and fused (fusion.fuse)."""
    from fusion import VIEWS, fuse, unview_boxes, view_image
    model.eval()
    dets = {}
    for xs, _, fs in loader:
        per = [([], [], []) for _ in xs]
        for view in VIEWS:
            with torch.autocast('cuda', dtype=torch.float16):
                out = model([view_image(x.to(dev, non_blocking=True), view) for x in xs])
            for i, (x, o) in enumerate(zip(xs, out)):
                per[i][0].append(unview_boxes(o['boxes'].float(), view, x.shape[1], x.shape[2]))
                per[i][1].append(o['scores'].float()); per[i][2].append(o['labels'])
        for f, (bl, sl, ll) in zip(fs, per):
            if views_out is not None:
                vi = torch.cat([torch.full((len(t),), k, dtype=torch.int8) for k, t in enumerate(sl)])
                views_out[f] = (torch.cat(bl).cpu().numpy().astype(np.float64), torch.cat(sl).cpu().numpy().astype(np.float64),
                                torch.cat(ll).cpu().numpy().astype(np.int64) - 1, vi.numpy())
            b, s, l = fuse(bl, sl, ll, [1.0] * len(VIEWS), infer.get('iou', 0.5), infer['max_det'], infer['conf'])
            dets[f] = (b.cpu().numpy().astype(np.float64), s.cpu().numpy().astype(np.float64), l.cpu().numpy().astype(np.int64) - 1)
    return dets
