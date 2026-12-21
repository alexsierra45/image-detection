"""EXP-022 (entrega 3, plan §4): do YOLO11s and Faster R-CNN hit different objects? CPU only.

    python tools/exp022.py [--a STEM] [--b STEM] [--limit N]

Default: a = EXP-010_frcnn_anch16_nms05_tta (final two-stage model), b = EXP-002_yolo11s_nms05_tta (YOLO11s with
NMS 0.5 + its TTA), the two inputs of the ensemble of IDEA-004. Each model is matched to the val GT with the
evaluator's greedy matching (tools/exp018.analyse) at the same BUDGET of boxes per tile (top-N by score, N in
100 / 300 / 1500) and at conf >= 0.25. Per class: objects hit by both, only by a, only by b, by neither.
Outputs: experiments/exp022/coverage.csv and summary.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp018 import analyse  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, load_dets  # noqa: E402

CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
OUT = EXP_DIR / 'exp022'


def top_n(dets, files, n):
    out = {}
    for f in files:
        b, s, l = dets[f]
        o = np.argsort(-s, kind='stable')[:n]
        out[f] = (b[o], s[o], l[o])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a', default='EXP-010_frcnn_anch16_nms05_tta')
    p.add_argument('--b', default='EXP-002_yolo11s_nms05_tta')
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    gt = load_annotations()
    files = get_split(gt)['val']
    if a.limit:
        files = files[:a.limit]
    da, _ = load_dets(PREDS_DIR / (a.a + '_val.npz'))
    db, _ = load_dets(PREDS_DIR / (a.b + '_val.npz'))
    rows = []
    for budget in ('top100', 'top300', 'top1500', 'conf0.25'):
        if budget.startswith('top'):
            n = int(budget[3:])
            xa, xb, thr = top_n(da, files, n), top_n(db, files, n), 0.0
        else:
            xa, xb, thr = da, db, 0.25
        Da, Ga = analyse(xa, gt, files)
        Db, Gb = analyse(xb, gt, files)
        ha, hb = Ga['mconf'] >= max(thr, 1e-12), Gb['mconf'] >= max(thr, 1e-12)
        boxes_a = float(np.mean([(xa[f][1] >= thr).sum() for f in files]))
        boxes_b = float(np.mean([(xb[f][1] >= thr).sum() for f in files]))
        for c in range(len(CLS)):
            m = Ga['cls'] == c
            r = {'budget': budget, 'class': CLS[c], 'n_gt': int(m.sum()), 'both': int((m & ha & hb).sum()),
                 'only_' + 'a': int((m & ha & ~hb).sum()), 'only_b': int((m & ~ha & hb).sum()),
                 'neither': int((m & ~ha & ~hb).sum()), 'boxes_per_tile_a': boxes_a, 'boxes_per_tile_b': boxes_b}
            r['recall_a'] = (r['both'] + r['only_a']) / r['n_gt']; r['recall_b'] = (r['both'] + r['only_b']) / r['n_gt']
            r['recall_union'] = 1 - r['neither'] / r['n_gt']
            rows.append(r)
            print('%-8s %-9s n %5d both %5d only_a %4d only_b %4d neither %5d  rec a %.3f b %.3f union %.3f' % (
                budget, CLS[c], r['n_gt'], r['both'], r['only_a'], r['only_b'], r['neither'], r['recall_a'], r['recall_b'],
                r['recall_union']), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'coverage.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({'a': a.a, 'b': a.b, 'files': len(files), 'rows': rows}, open(OUT / 'summary.json', 'w'), indent=1)
    print('->', OUT)


if __name__ == '__main__':
    main()
