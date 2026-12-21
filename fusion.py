"""Fusion of detections from several views (TTA, IDEA-005) or several models (ensemble, IDEA-004). CHG-016.

fuse(): per image and class, the union of all detections is clustered around the boxes kept by NMS (IoU > iou_thr);
each cluster becomes ONE box whose coordinates are the score-weighted mean of its members (box voting) and whose
score is sum(member scores * weight) / sum(weights), capped at 1. A box that only one of n sources found therefore
gets its score divided by n, as in Weighted Boxes Fusion [R12, §3] (rescaling by the number of sources that agree);
the clustering is NMS-based (vectorised) instead of WBF's sequential pass, so it is an approximation of WBF.

D4 views: 8 combinations of horizontal flip and k*90 deg rotation; box_op maps boxes through the same operations
as the training augmentation (tv_detectors.XviewDet) so predictions can be mapped back to the original frame.
"""
import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

VIEWS = [(flip, k) for k in range(4) for flip in (False, True)]   # (hflip, number of 90 deg CCW rotations)


def box_op(boxes, op, h, w):
    """boxes (N, 4) xyxy in a (h, w) image -> boxes after `op` ('flip' | 'rot'), new (h, w)."""
    if op == 'flip':
        return torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], 1), h, w
    # rot: 90 deg counter-clockwise, (x, y) -> (y, w - x), as np.rot90 / torch.rot90(dims=(1, 2))
    return torch.stack([boxes[:, 1], w - boxes[:, 2], boxes[:, 3], w - boxes[:, 0]], 1), w, h


def view_image(x, view):
    """x (C, H, W) tensor -> transformed view."""
    flip, k = view
    if flip:
        x = torch.flip(x, dims=(2,))
    return torch.rot90(x, k, dims=(1, 2)) if k else x


def unview_boxes(boxes, view, h, w):
    """Boxes predicted on view(x) of an original (h, w) image -> boxes in the original frame."""
    flip, k = view
    vh, vw = (w, h) if k % 2 else (h, w)              # size of the viewed image
    for _ in range((4 - k) % 4):                       # inverse of k CCW rotations = (4 - k) more rotations
        boxes, vh, vw = box_op(boxes, 'rot', vh, vw)
    if flip:
        boxes, vh, vw = box_op(boxes, 'flip', vh, vw)
    assert (vh, vw) == (h, w)
    return boxes


def fuse(boxes, scores, labels, weights, iou_thr=0.5, max_det=1500, conf=0.001):
    """boxes/scores/labels: lists (one per source) of tensors for ONE image; weights: list of floats.
    Returns fused (boxes, scores, labels) sorted by score, at most max_det, scores >= conf."""
    src_w = torch.cat([torch.full((len(s),), float(wt), device=s.device) for s, wt in zip(scores, weights)])
    b, s, l = torch.cat(boxes).float(), torch.cat(scores).float(), torch.cat(labels)
    if len(b) == 0:
        return b, s, l
    keep = batched_nms(b, s, l, iou_thr)
    out_b, out_s, out_l = [], [], []
    for c in l[keep].unique():
        kc = keep[l[keep] == c]
        mc = torch.nonzero(l == c).squeeze(1)
        iou = box_iou(b[kc], b[mc])                     # (kept, members of class c)
        best, arg = iou.max(0)                          # each member -> its kept box (a kept box matches itself, IoU 1)
        ok = best > iou_thr
        arg, mc = arg[ok], mc[ok]
        ws = s[mc] * src_w[mc]
        num = torch.zeros(len(kc), 4, device=b.device).index_add_(0, arg, b[mc] * ws[:, None])
        den = torch.zeros(len(kc), device=b.device).index_add_(0, arg, ws)
        out_b.append(num / den.clamp_min(1e-12)[:, None])
        out_s.append((den / sum(weights)).clamp(max=1.0))
        out_l.append(torch.full((len(kc),), int(c), device=b.device, dtype=l.dtype))
    b, s, l = torch.cat(out_b), torch.cat(out_s), torch.cat(out_l)
    order = torch.argsort(s, descending=True)[:max_det]
    order = order[s[order] >= conf]
    return b[order], s[order], l[order]


def fuse_groups(boxes, scores, labels, views, n_views, iou_thr=0.5, max_det=1500, conf=0.001):
    """Same output as fuse() with equal weights (TTA over n_views views), plus the group structure (EXP-018/019).

    boxes/scores/labels/views: tensors of ALL members of ONE image (views = view index of each member).
    Returns dict with the fused b, s, l (identical to fuse()) and, per fused box:
      k     number of distinct views in the group,
      n     number of members (a view can contribute more than one box),
      vconf mean over the k views of each view's best score in the group,
    and assign: index of the fused output box of each input member (-1: unassigned or cut by max_det / conf)."""
    nm = len(boxes)
    empty = dict(b=boxes[:0].float(), s=scores[:0].float(), l=labels[:0], k=labels[:0], n=labels[:0],
                 vconf=scores[:0].float(), assign=torch.full((nm,), -1, dtype=torch.long))
    if nm == 0:
        return empty
    b, s, l = boxes.float(), scores.float(), labels
    keep = batched_nms(b, s, l, iou_thr)
    out_b, out_s, out_l, out_k, out_n, out_v, pre = [], [], [], [], [], [], torch.full((nm,), -1, dtype=torch.long)
    off = 0
    for c in l[keep].unique():                          # same loop order as fuse()
        kc = keep[l[keep] == c]
        mc = torch.nonzero(l == c).squeeze(1)
        best, arg = box_iou(b[kc], b[mc]).max(0)
        ok = best > iou_thr
        arg, mc = arg[ok], mc[ok]
        ws = s[mc]
        num = torch.zeros(len(kc), 4).index_add_(0, arg, b[mc] * ws[:, None])
        den = torch.zeros(len(kc)).index_add_(0, arg, ws)
        out_b.append(num / den.clamp_min(1e-12)[:, None])
        out_s.append((den / n_views).clamp(max=1.0))
        out_l.append(torch.full((len(kc),), int(c), dtype=l.dtype))
        best_v = torch.zeros(len(kc) * n_views).scatter_reduce(0, arg * n_views + views[mc].long(), ws, 'amax')
        best_v = best_v.view(len(kc), n_views)
        k = (best_v > 0).sum(1)
        out_k.append(k); out_n.append(torch.bincount(arg, minlength=len(kc))); out_v.append(best_v.sum(1) / k.clamp_min(1))
        pre[mc] = off + arg
        off += len(kc)
    fb, fs, fl = torch.cat(out_b), torch.cat(out_s), torch.cat(out_l)
    order = torch.argsort(fs, descending=True)[:max_det]
    order = order[fs[order] >= conf]
    pos = torch.full((off,), -1, dtype=torch.long)
    pos[order] = torch.arange(len(order))
    assign = torch.where(pre >= 0, pos[pre.clamp_min(0)], pre)
    return dict(b=fb[order], s=fs[order], l=fl[order], k=torch.cat(out_k)[order], n=torch.cat(out_n)[order],
                vconf=torch.cat(out_v)[order], assign=assign)


def group_features(boxes, scores, labels, views, n_views, iou_thr=0.5):
    """ALL groups of fuse() for ONE image, before the score / max_det / conf cut (EXP-019/020: re-scoring with the
    grouped boxes fixed). Groups are listed in the same order as fuse() builds them, so scoring them with
    clamp(sum_all / n_views, max=1) and cutting like fuse() reproduces fuse() exactly.
    Returns dict: b (G, 4) fused box (score-weighted mean of ALL members, as fuse), l (G,), sum_all (G,) sum of all
    member scores, vmax (G, n_views) best score of each view in the group (0 if absent), miou (G,) mean pairwise IoU
    between the views' best boxes (1 when k = 1)."""
    if len(boxes) == 0:
        z = scores[:0].float()
        return dict(b=boxes[:0].float(), l=labels[:0], sum_all=z, vmax=z.new_zeros((0, n_views)), miou=z)
    b, s, l = boxes.float(), scores.float(), labels
    keep = batched_nms(b, s, l, iou_thr)
    out = {k: [] for k in ('b', 'l', 'sum_all', 'vmax', 'miou')}
    for c in l[keep].unique():
        kc = keep[l[keep] == c]
        mc = torch.nonzero(l == c).squeeze(1)
        best, arg = box_iou(b[kc], b[mc]).max(0)
        ok = best > iou_thr
        arg, mc = arg[ok], mc[ok]
        ws, G = s[mc], len(kc)
        num = torch.zeros(G, 4).index_add_(0, arg, b[mc] * ws[:, None])
        den = torch.zeros(G).index_add_(0, arg, ws)
        key = arg * n_views + views[mc].long()
        vmax = torch.zeros(G * n_views).scatter_reduce(0, key, ws, 'amax')
        is_max = ws == vmax[key]
        big = len(mc) + 1
        first = torch.full((G * n_views,), big, dtype=torch.long).scatter_reduce(
            0, key[is_max], torch.arange(len(mc))[is_max], 'amin')
        valid = first < big
        rep = torch.zeros(G * n_views, 4)
        rep[valid] = b[mc][first[valid]]
        rep, valid = rep.view(G, n_views, 4), valid.view(G, n_views)
        lt = torch.maximum(rep[:, :, None, :2], rep[:, None, :, :2])
        rb = torch.minimum(rep[:, :, None, 2:], rep[:, None, :, 2:])
        inter = (rb - lt).clamp(min=0).prod(-1)
        area = (rep[:, :, 2:] - rep[:, :, :2]).clamp(min=0).prod(-1)
        iou = inter / (area[:, :, None] + area[:, None, :] - inter).clamp_min(1e-9)
        pair = valid[:, :, None] & valid[:, None, :] & torch.triu(torch.ones(n_views, n_views, dtype=torch.bool), 1)
        npair = pair.sum((1, 2))
        miou = torch.where(npair > 0, (iou * pair).sum((1, 2)) / npair.clamp_min(1), torch.ones(G))
        out['b'].append(num / den.clamp_min(1e-12)[:, None]); out['l'].append(torch.full((G,), int(c), dtype=l.dtype))
        out['sum_all'].append(den); out['vmax'].append(vmax.view(G, n_views)); out['miou'].append(miou)
    return {k: torch.cat(v) for k, v in out.items()}


def cut(b, s, l, max_det=1500, conf=0.001):
    """The export cut of fuse(): sort by score, keep max_det, then score >= conf."""
    order = torch.argsort(s, descending=True)[:max_det]
    order = order[s[order] >= conf]
    return b[order], s[order], l[order]
