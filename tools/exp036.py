"""EXP-036 (entrega final, DEC-014): fewer exported detections from the final model. CPU only.

    python tools/exp036.py [--n-boot 200] [--procs 8]

Final model (DEC-013): ens_final_f17b_y5_y30_y33 = fusion.fuse of 4 members with TTA (weights 1, IoU 0.5).
Two knobs, crossed, no retraining:
  conf       global export threshold on the fused score: 0.001 (control), 0.01, 0.02, 0.05
  min_agree  consensus: keep a fused box only if >= k of the 4 members have a box of the SAME class with IoU >= 0.5
             (any member score in its npz, i.e. >= 0.001): k = 1 (no filter, control), 2, 3
Reports, per variant: mAP@50, AP per class, mean accuracy / precision / recall, boxes per tile; and the paired
bootstrap over the 55 val SCENES (same scheme as EXP-028) of mAP@50 against the control (0.001, k = 1).
Outputs: experiments/exp036/{variants.csv,pairs.csv,summary.json}.
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import det_metrics  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, load_dets, scene_of  # noqa: E402

OUT = EXP_DIR / 'exp036'
CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
FINAL = 'ens_final_f17b_y5_y30_y33'
MEMBERS = {'f17b': 'EXP-017b_frcnn_rot90_36ep_nms05_tta', 'y5': 'EXP-005_yolo11s_1024_nms05_tta',
           'y30': 'EXP-030_yolo11m_1024_nms05_tta', 'y33': 'EXP-033_yolo11l_1024_rot90_nms05_tta'}
CONFS = [0.001, 0.01, 0.02, 0.05]
AGREES = [1, 2, 3]
CONTROL = 'c0.001_k1'
BOOT = ['c0.001_k2', 'c0.001_k3', 'c0.01_k1', 'c0.01_k2', 'c0.02_k1', 'c0.02_k2', 'c0.05_k1', 'c0.05_k2']

REC, SCENE_IMGS = {}, []          # globals shared with the workers (fork)


def n_agree(b, l, members_f):
    """Number of members with a same-class box of IoU >= 0.5 for each fused box (b, l)."""
    cnt = np.zeros(len(b), np.int64)
    if not len(b):
        return cnt
    bt, lt = torch.from_numpy(b).float(), torch.from_numpy(l)
    for mb, _, ml in members_f:
        if not len(mb):
            continue
        iou = box_iou(bt, torch.from_numpy(mb).float())
        same = lt[:, None] == torch.from_numpy(ml)[None, :]
        cnt += ((iou >= 0.5) & same).any(1).numpy().astype(np.int64)
    return cnt


def _boot_job(args):
    base, new, seed, n_boot = args
    rng = np.random.default_rng(seed)
    n_sc = len(SCENE_IMGS)
    ra, rb = REC[base], REC[new]
    d = []
    for _ in range(n_boot):
        ix = np.concatenate([SCENE_IMGS[i] for i in rng.integers(0, n_sc, n_sc)])
        d.append(det_metrics._quick(rb.subset(ix), 'mAP50') - det_metrics._quick(ra.subset(ix), 'mAP50'))
    return (base, new), np.array(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-boot', type=int, default=200)
    p.add_argument('--procs', type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    gt = load_annotations()
    files = get_split(gt)['val']
    scenes = [scene_of(f) for f in files]
    uniq = sorted(set(scenes))
    SCENE_IMGS.extend(np.array([i for i, s in enumerate(scenes) if s == u]) for u in uniq)

    fin, fs = load_dets(PREDS_DIR / ('%s_val.npz' % FINAL))
    assert fs == files
    mem = {}
    for k, s in MEMBERS.items():
        d, fs = load_dets(PREDS_DIR / ('%s_val.npz' % s))
        assert fs == files, s
        mem[k] = d
    agree = {f: n_agree(fin[f][0], fin[f][2], [mem[k][f] for k in MEMBERS]) for f in files}
    tot = np.concatenate([agree[f] for f in files])
    print('agreement of fused boxes (k = 0..4):', np.bincount(tot, minlength=5).tolist(), flush=True)

    rows = []
    for c in CONFS:
        for k in AGREES:
            name = 'c%g_k%d' % (c, k)
            dets = {}
            for f in files:
                b, s, l = fin[f]
                m = (s >= c) & (agree[f] >= k)
                dets[f] = (b[m], s[m], l[m])
            REC[name] = det_metrics.match(dets, gt, files)
            mt = det_metrics.metrics(REC[name])
            row = {'variant': name, 'conf': c, 'min_agree': k, 'mAP50': mt['mAP50'],
                   **{'AP_' + cl: mt['AP_' + cl] for cl in CLS}, 'mean_recall': mt['mean_recall'],
                   'mean_precision': mt['mean_precision'], 'mean_accuracy': mt['mean_accuracy'],
                   'n_det': mt['n_det'], 'boxes_per_tile': mt['n_det'] / len(files)}
            rows.append(row)
            print('VAR %-11s mAP50 %.4f mAcc %.4f mPrec %.4f mRec %.4f boxes %d (%.0f/tile)  %s' % (
                name, mt['mAP50'], mt['mean_accuracy'], mt['mean_precision'], mt['mean_recall'], mt['n_det'],
                row['boxes_per_tile'], ' '.join('%s %.4f' % (cl, mt['AP_' + cl]) for cl in CLS)), flush=True)
    by = {r['variant']: r for r in rows}
    assert abs(by[CONTROL]['mAP50'] - 0.5903) < 2e-4, by[CONTROL]['mAP50']     # reproduces EXP-028 (59.03)

    jobs = [(CONTROL, n, 3600 + i, a.n_boot) for i, n in enumerate(BOOT)]
    with Pool(a.procs) as pool:
        boots = dict(pool.map(_boot_job, jobs))
    pair_rows = []
    summary = {'n_scenes': len(uniq), 'n_boot': a.n_boot, 'agree_hist': np.bincount(tot, minlength=5).tolist(),
               'pairs': {}}
    for n in BOOT:
        d = boots[(CONTROL, n)]
        delta = by[n]['mAP50'] - by[CONTROL]['mAP50']
        lo, hi = np.percentile(d, [2.5, 97.5])
        r = {'base': CONTROL, 'new': n, 'delta': delta, 'ci_lo': lo, 'ci_hi': hi, 'p_ge0': float((d >= 0).mean()),
             'verdict': 'mejora' if lo > 0 else ('empeora' if hi < 0 else 'no concluyente'),
             'd_boxes': by[n]['n_det'] / by[CONTROL]['n_det'] - 1,
             'd_mean_accuracy': by[n]['mean_accuracy'] - by[CONTROL]['mean_accuracy'],
             'd_mean_precision': by[n]['mean_precision'] - by[CONTROL]['mean_precision'],
             **{'dAP_' + c: by[n]['AP_' + c] - by[CONTROL]['AP_' + c] for c in CLS}}
        pair_rows.append(r)
        summary['pairs'][n] = {k: v for k, v in r.items() if k not in ('base', 'new')}
        print('PAIR %s -> %-10s Δ %+.2f pp IC95 [%+.2f, %+.2f] %s | cajas %+.0f%% mAcc %+.1f mPrec %+.1f' % (
            CONTROL, n, 100 * delta, 100 * lo, 100 * hi, r['verdict'], 100 * r['d_boxes'],
            100 * r['d_mean_accuracy'], 100 * r['d_mean_precision']), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rr in (('variants.csv', rows), ('pairs.csv', pair_rows)):
        with open(OUT / name, 'w', newline='') as o:
            w = csv.DictWriter(o, fieldnames=list(rr[0]), lineterminator='\n'); w.writeheader(); w.writerows(rr)
    summary['variants'] = rows
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    print('->', OUT)


if __name__ == '__main__':
    main()
