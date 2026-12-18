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
