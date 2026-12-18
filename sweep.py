"""Experiment definitions, one SLURM job per name (DEC-003): `python sweep.py <name> [<name> ...]`.

Each name maps to (run_id, exp_id, phase, change, cfg). One factor changes with respect to the stated base.
Runs already in experiments/experiments.csv are skipped, so a job can be resubmitted after a failure.
"""
import os
import sys

os.environ.setdefault('YOLO_OFFLINE', '1')
from train_det import DEFAULT_CFG, merge_cfg, run  # noqa: E402

# EXP-001: yolo11n COCO, 640, flips, max_det 1500, conf 0.001.
# ISS-006/CHG-010: Ultralytics `time` (hours) REPLACES `epochs` (re-estimated after epoch 1) and EarlyStopping
# (patience 100) stops it; every YOLO run shares the same 2.1 h budget so EXP-001/002 differ only in size.
BASE = merge_cfg(DEFAULT_CFG, yolo_args={'time': 2.1})

# Delivery 2 base (EXP-009): Faster R-CNN with the schedule of EXP-007 (18 epochs, batch 8, SGD 0.01, guard 1.9 h)
FRCNN = merge_cfg(BASE, family='tv', model='fasterrcnn_r50_fpn_v2', epochs=18, batch=8,
                  tv_args={'lr': 0.01, 'max_hours': 1.9})
# Base of P9: EXP-010 (anchors 16-256) with the second-stage NMS 0.5 adopted in EXP-013
FRCNN2 = merge_cfg(FRCNN, infer={'iou': 0.5}, tv_args={'anchor_sizes': [16, 32, 64, 128, 256]})

RUNS = {
    # end-to-end check of the pipeline on 5 % of the data (debug-gpu, 20 min)
    'smoke': ('SMOKE_yolo11n', 'SMOKE', 'P0', 'smoke test (5 % train, 2 épocas)',
              merge_cfg(BASE, epochs=2, fraction=0.05, yolo_args={'cache': False, 'workers': 4, 'time': None})),
    'smoke_tv': ('SMOKE_retinanet', 'SMOKE', 'P0', 'smoke test torchvision (5 % train, 1 época)',
                 merge_cfg(BASE, family='tv', model='retinanet_r50_fpn_v2', epochs=1, fraction=0.05, batch=4,
                           tv_args={'workers': 4, 'eval_every': 1})),
    # P1: YOLO, model size (base: EXP-001)
    'exp001': ('EXP-001_yolo11n', 'EXP-001', 'P1', 'YOLO11n COCO, 640, presupuesto 2,1 h (baseline)', BASE),
    'exp002': ('EXP-002_yolo11s', 'EXP-002', 'P1', 'talla s', merge_cfg(BASE, model='yolo11s')),   # ran with time 2.1
    'exp003': ('EXP-003_yolo11m', 'EXP-003', 'P1', 'talla m', merge_cfg(BASE, model='yolo11m')),
    # P2: pretrained COCO vs from scratch (base: EXP-001, the cheapest size)
    'exp004': ('EXP-004_yolo11n_scratch', 'EXP-004', 'P2', 'desde cero (sin COCO)', merge_cfg(BASE, pretrained=False)),
    # P4: classic single-stage detectors from torchvision (COCO), same split and metric
    'exp006': ('EXP-006_ssd300', 'EXP-006', 'P4', 'SSD300-VGG16 COCO, entrada 300 (original)',
               merge_cfg(BASE, family='tv', model='ssd300_vgg16', epochs=24, batch=32,
                         tv_args={'lr': 0.01, 'max_hours': 1.4})),   # CHG-009
    'exp007': ('EXP-007_retinanet', 'EXP-007', 'P4', 'RetinaNet-R50-FPN v2 COCO, entrada 800 (original)',
               merge_cfg(BASE, family='tv', model='retinanet_r50_fpn_v2', epochs=18, batch=8,   # CHG-009: 24 -> 18 ép.
                         tv_args={'lr': 0.01, 'max_hours': 1.9})),
    # ---- delivery 2 (DEC-007): two-stage Faster R-CNN, same split / metric / inference (CHG-013) ----
    'smoke_frcnn': ('SMOKE_frcnn', 'SMOKE', 'P0', 'smoke test Faster R-CNN (5 % train, 1 época)',
                    merge_cfg(FRCNN, epochs=1, fraction=0.05, tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None})),
    'smoke_frcnn1024': ('SMOKE_frcnn1024', 'SMOKE', 'P0', 'smoke test Faster R-CNN entrada 1024 (memoria)',
                        merge_cfg(FRCNN, epochs=1, fraction=0.05, tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None,
                                                                         'min_size': 1024})),
    # P6: one stage vs two stages, same backbone family, input, schedule and inference as EXP-007 (RetinaNet)
    'exp009': ('EXP-009_frcnn', 'EXP-009', 'P6', 'Faster R-CNN R50-FPN v2 COCO, entrada 800 (dos etapas)', FRCNN),
    # P7: single factors on EXP-009
    'exp010': ('EXP-010_frcnn_anch16', 'EXP-010', 'P7', 'anclas RPN 16-256 (en vez de 32-512)',
               merge_cfg(FRCNN, tv_args={'anchor_sizes': [16, 32, 64, 128, 256]})),
    'exp011': ('EXP-011_frcnn_1024', 'EXP-011', 'P7', 'entrada 1024 (en vez de 800)',
               merge_cfg(FRCNN, tv_args={'min_size': 1024})),
    'exp012': ('EXP-012_frcnn_mbv3', 'EXP-012', 'P7', 'backbone MobileNetV3-Large-FPN (en vez de ResNet50-FPN)',
               merge_cfg(FRCNN, model='fasterrcnn_mbv3_fpn')),
    # P9 (next-ideas 2026-12-16): one factor each over EXP-010, evaluated with NMS 0.5 (EXP-013), so the base for
    # the comparison is EXP-010_frcnn_anch16_nms05 (same weights selection rule, val mAP@50)
    'smoke_frcnn2': ('SMOKE_frcnn2', 'SMOKE', 'P0', 'smoke test EXP-015/017 (muestreo 512/2048 + rot90, 5 % train)',
                     merge_cfg(FRCNN, epochs=1, fraction=0.05, infer={'iou': 0.5},
                               tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None, 'anchor_sizes': [16, 32, 64, 128, 256],
                                        'rpn_batch': 512, 'box_batch': 2048, 'rot90': True, 'min_size': 1024})),
    'exp015': ('EXP-015_frcnn_samp', 'EXP-015', 'P9', 'muestreo por imagen RPN 256->512 anclas, cabeza 512->2048 RoIs',
               merge_cfg(FRCNN2, tv_args={'rpn_batch': 512, 'box_batch': 2048})),
    'exp016': ('EXP-016_frcnn_anch16_1024', 'EXP-016', 'P9', 'entrada 1024 (en vez de 800)',
               merge_cfg(FRCNN2, tv_args={'min_size': 1024})),
    'exp017': ('EXP-017_frcnn_rot90', 'EXP-017', 'P9', 'aumento con giros aleatorios de 90 grados',
               merge_cfg(FRCNN2, tv_args={'rot90': True})),
}


def size_run(size_model):
    """P3: input resolution 1024 on the chosen size (EXP-005)."""
    return ('EXP-005_%s_1024' % size_model, 'EXP-005', 'P3', 'imgsz 1024 (objetos pequeños)',
            merge_cfg(BASE, model=size_model, imgsz=1024, batch=8))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        if name.startswith('exp005_'):
            spec = size_run(name.split('_', 1)[1])
        else:
            spec = RUNS[name]
        run(*spec)
