"""EXP-018: post-processing of saved val detections to export fewer boxes and rank the correct ones higher. CPU only.

    python tools/postproc.py <stem> [<stem> ...]        (stem = experiments/preds/<stem>_val.npz)

1) FP diagnosis (conf >= 0.001 and >= 0.05), each false positive is classified by its best overlap with the GT:
   - duplicate:    IoU > 0.5 with a GT of its class that another (higher-scored) detection already matched;
   - localisation: 0.1 < IoU <= 0.5 with a GT of its class;
   - class:        IoU > 0.5 with a GT of ANOTHER class (e.g. a car also predicted as Truck);
   - background:   none of the above.
2) Cross-class suppression variants (per image, class-agnostic NMS over all classes at IoU t; same-class overlaps
   above 0.5 were already removed by the per-class NMS 0.5): 'hard' drops the suppressed box, 'soft' multiplies its
   score by f (keeps the recall of genuinely ambiguous boxes, pushes them down the ranking).
3) Every variant x export threshold: the 4 challenge metrics and n_det.
Writes experiments/infer/<stem>_postproc.csv and <stem>_fpdiag.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou, nms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import det_metrics  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, load_annotations, load_dets  # noqa: E402

CONFS = [0.001, 0.005, 0.01, 0.02, 0.05]
VARIANTS = [('none', None, None)] + [('hard', t, None) for t in (0.6, 0.7, 0.8)] + \
           [('soft', t, f) for t in (0.6, 0.7) for f in (0.1, 0.3)]
KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall']


def diagnose(dets, gt, files, min_conf):
    """Counts of FP types per class (greedy matching identical to det_metrics.match)."""
    n = len(CATEGORIES)
    cnt = {CATEGORIES[c]: {'tp': 0, 'duplicate': 0, 'localisation': 0, 'class': 0, 'background': 0} for c in range(n)}
    for f in files:
        b, s, l = dets[f]
        keep = s >= min_conf
        b, s, l = b[keep], s[keep], l[keep]
        gb, gl = gt[f]['boxes'].astype(float), gt[f]['labels']
        if len(b) == 0:
            continue
        iou_all = box_iou(torch.from_numpy(b), torch.from_numpy(gb)).numpy() if len(gb) else np.zeros((len(b), 0))
        # IoU with the +1 px convention is used for the TP decision (det_metrics._iou_matrix); torchvision's is only
        # used to classify the FPs, where the exact convention does not matter
        for c in range(n):
            m = np.flatnonzero(l == c)
            if len(m) == 0:
                continue
            m = m[np.argsort(-s[m])]
            gc = np.flatnonzero(gl == c)
            tp = np.zeros(len(m), bool)
            used = np.zeros(len(gc), bool)
            if len(gc):
                iou = det_metrics._iou_matrix(b[m], gb[gc])
                best, arg = iou.max(1), iou.argmax(1)
                for k in np.flatnonzero(best > det_metrics.IOU_THR):
                    if not used[arg[k]]:
                        used[arg[k]] = tp[k] = True
            name = CATEGORIES[c]
            cnt[name]['tp'] += int(tp.sum())
            for k in np.flatnonzero(~tp):
                row = iou_all[m[k]]
                same = row[gc].max() if len(gc) else 0.0
                other = row[gl != c].max() if (gl != c).any() else 0.0
                if same > 0.5:
                    cnt[name]['duplicate'] += 1
                elif other > 0.5:
                    cnt[name]['class'] += 1
                elif same > 0.1:
                    cnt[name]['localisation'] += 1
                else:
                    cnt[name]['background'] += 1
    return cnt


def cross_class(dets, files, mode, t, factor):
    if mode == 'none':
        return dets
    out = {}
    for f in files:
        b, s, l = dets[f]
        if len(b) == 0:
            out[f] = (b, s, l)
            continue
        bt, st = torch.from_numpy(b).float(), torch.from_numpy(s).float()
        keep = nms(bt, st, t).numpy()                 # class-agnostic
        if mode == 'hard':
            out[f] = (b[keep], s[keep], l[keep])
        else:
            s2 = s * factor
            s2[keep] = s[keep]
            out[f] = (b, s2, l)
    return out


def main():
    gt = load_annotations()
    for stem in sys.argv[1:]:
        dets, files = load_dets(PREDS_DIR / (stem + '_val.npz'))
        diag = {str(c): diagnose(dets, gt, files, c) for c in (0.001, 0.05)}
        print(stem, 'FP diagnosis', json.dumps(diag), flush=True)
        out = EXP_DIR / 'infer'
        out.mkdir(exist_ok=True)
        json.dump(diag, open(out / (stem + '_fpdiag.json'), 'w'), indent=1)
        rows = []
        for mode, t, fac in VARIANTS:
            d = cross_class(dets, files, mode, t, fac)
            rec = det_metrics.match(d, gt, files)
            for c in CONFS:
                m = det_metrics.metrics(rec.filter(c, 1500))
                rows.append({'variant': mode, 'iou': t, 'factor': fac, 'conf': c, 'n_det': m['n_det'],
                             **{k: round(m[k], 5) for k in KEYS}, **{'AP_' + v: round(m['AP_' + v], 5) for v in CATEGORIES.values()}})
                print(rows[-1], flush=True)
        with open(out / (stem + '_postproc.csv'), 'w', newline='') as ofs:
            w = csv.DictWriter(ofs, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print('->', out / (stem + '_postproc.csv'))


if __name__ == '__main__':
    main()
