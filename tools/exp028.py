"""EXP-028 (entrega 3, plan §5.1-5.3): final selection. Ablation + paired bootstrap over SCENES. CPU only (CHG-027).

    python tools/exp028.py [--n-boot 200] [--procs 8] [--conf 0.001]

Variants (val predictions in experiments/preds/<stem>_val.npz; the leave-one-out ensembles are built here with the
same fusion.fuse as tools/ensemble.py, weights 1, IoU 0.5):
  control    EXP-010 + NMS 0.5 + TTA (model sent in delivery 2, 53.90)
  single     best single detector: EXP-032 (YOLO11m 1024 + rot90) with TTA (55.78); also EXP-017b (FRCNN) with TTA
  ens4/5/6   EXP-029b / EXP-029d (best confirmed) / EXP-029e (+ RT-DETR-L)
  ens5_E4    EXP-029d rescored by EXP-024 E4 (out-of-fold)
  loo_<m>    EXP-029d without member m (ablation: contribution of m = ens5 - loo_<m>)
Uncertainty (plan §5.2): the 55 val scenes are resampled WITH replacement (whole scenes, all their tiles), the same
resample for both members of a pair, and mAP@50 is recomputed from the matched detections. Zone dependence: the
difference is recomputed leaving out one scene at a time (jackknife); reported: min / max and the scenes whose
removal changes it most.
Outputs: experiments/exp028/{variants.csv,pairs.csv,summary.json}.
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import det_metrics  # noqa: E402
from fusion import fuse  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, load_dets, scene_of  # noqa: E402

OUT = EXP_DIR / 'exp028'
CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
STEMS = {
    'control': 'EXP-010_frcnn_anch16_nms05_tta',
    'single_y32': 'EXP-032_yolo11m_1024_rot90_nms05_tta',
    'single_f17b': 'EXP-017b_frcnn_rot90_36ep_nms05_tta',
    'ens4': 'ens_e29_17b_y5_y3_y30',
    'ens5': 'ens_e29_17b_y5_y3_y30_y33',
    'ens6_rtdetr': 'ens_e29_5_rtdetr',
    'ens5_E4': 'ens_e29_17b_y5_y3_y30_y33_e24E4',
}
ENS5 = {'f17b': 'EXP-017b_frcnn_rot90_36ep_nms05_tta', 'y5': 'EXP-005_yolo11s_1024_nms05_tta',
        'y3': 'EXP-003_yolo11m_nms05_tta', 'y30': 'EXP-030_yolo11m_1024_nms05_tta',
        'y33': 'EXP-033_yolo11l_1024_rot90_nms05_tta'}
# (base, new): bootstrap of metric(new) - metric(base); jackknife only for the decision pairs
PAIRS = [('control', 'ens5'), ('single_y32', 'ens5'), ('single_f17b', 'ens5'), ('ens4', 'ens5'),
         ('ens5', 'ens6_rtdetr'), ('ens5', 'ens5_E4'), ('control', 'single_y32')] + \
        [('loo_' + m, 'ens5') for m in ENS5]
JACK = {('control', 'ens5'), ('single_y32', 'ens5'), ('ens5', 'ens6_rtdetr'), ('ens5', 'ens5_E4')}

REC, SCENE_IMGS = {}, []          # globals shared with the workers (fork)


def loo_dets(files, drop):
    srcs = [load_dets(PREDS_DIR / ('%s_val.npz' % s))[0] for m, s in ENS5.items() if m != drop]
    torch.set_num_threads(1)
    out = {}
    for f in files:
        bl, sl, ll = zip(*[(torch.from_numpy(d[f][0]), torch.from_numpy(d[f][1]), torch.from_numpy(d[f][2])) for d in srcs])
        b, s, l = fuse(list(bl), list(sl), list(ll), [1.0] * len(srcs), 0.5, 1500, 0.001)
        out[f] = (b.numpy().astype(np.float64), s.numpy().astype(np.float64), l.numpy().astype(np.int64))
    return out


def _loo_job(args):
    files, m = args
    return m, loo_dets(files, m)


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


def _jack_job(args):
    base, new, k = args
    ix = np.concatenate([SCENE_IMGS[i] for i in range(len(SCENE_IMGS)) if i != k])
    return (base, new, k), det_metrics._quick(REC[new].subset(ix), 'mAP50') - det_metrics._quick(REC[base].subset(ix), 'mAP50')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-boot', type=int, default=200)
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--conf', type=float, default=0.001)
    a = p.parse_args()
    gt = load_annotations()
    files = get_split(gt)['val']
    scenes = [scene_of(f) for f in files]
    uniq = sorted(set(scenes))
    SCENE_IMGS.extend(np.array([i for i, s in enumerate(scenes) if s == u]) for u in uniq)

    dets = {}
    for k, s in STEMS.items():
        d, fs = load_dets(PREDS_DIR / ('%s_val.npz' % s))
        assert fs == files, s
        dets[k] = d
    with Pool(min(a.procs, len(ENS5))) as pool:
        for m, d in pool.map(_loo_job, [(files, m) for m in ENS5]):
            dets['loo_' + m] = d
    rows = []
    for k, d in dets.items():
        REC[k] = det_metrics.match(d, gt, files).filter(a.conf)
        m = det_metrics.metrics(REC[k])
        row = {'variant': k, 'stem': STEMS.get(k, 'ens5 sin ' + k[4:]), 'mAP50': m['mAP50'],
               **{'AP_' + c: m['AP_' + c] for c in CLS}, 'mean_recall': m['mean_recall'],
               'mean_precision': m['mean_precision'], 'mean_accuracy': m['mean_accuracy'],
               'boxes_per_tile': m['n_det'] / len(files)}
        rows.append(row)
        print('VAR %-12s mAP50 %.4f  %s  boxes/tile %.0f' % (k, m['mAP50'], ' '.join('%s %.4f' % (c, m['AP_' + c]) for c in CLS),
                                                         row['boxes_per_tile']), flush=True)
    by = {r['variant']: r for r in rows}

    jobs = [(b, n, 1000 + i, a.n_boot) for i, (b, n) in enumerate(PAIRS)]
    jjobs = [(b, n, k) for (b, n) in PAIRS if (b, n) in JACK for k in range(len(uniq))]
    with Pool(a.procs) as pool:
        boots = dict(pool.map(_boot_job, jobs))
        jack = pool.map(_jack_job, jjobs)
    pair_rows, summary = [], {'n_scenes': len(uniq), 'n_boot': a.n_boot, 'conf': a.conf, 'pairs': {}}
    for b, n in PAIRS:
        d = boots[(b, n)]
        delta = by[n]['mAP50'] - by[b]['mAP50']
        lo, hi = np.percentile(d, [2.5, 97.5])
        r = {'base': b, 'new': n, 'delta': delta, 'ci_lo': lo, 'ci_hi': hi, 'p_le0': float((d <= 0).mean()),
             'verdict': 'mejora' if lo > 0 else ('empeora' if hi < 0 else 'no concluyente'),
             **{'dAP_' + c: by[n]['AP_' + c] - by[b]['AP_' + c] for c in CLS}}
        jk = sorted(((v, uniq[k]) for (bb, nn, k), v in jack if (bb, nn) == (b, n)), key=lambda t: t[0])
        if jk:
            r.update({'jack_min': jk[0][0], 'jack_max': jk[-1][0], 'jack_sign_flips': int(sum((v > 0) != (delta > 0) for v, _ in jk))})
            infl = sorted(jk, key=lambda t: -abs(t[0] - delta))[:3]
            r['most_influential'] = '; '.join('%s %+.2f' % (s, 100 * (v - delta)) for v, s in infl)
        pair_rows.append(r)
        summary['pairs']['%s->%s' % (b, n)] = {k: v for k, v in r.items() if k not in ('base', 'new')}
        print('PAIR %-12s -> %-12s Δ %+.2f pp  IC95 [%+.2f, %+.2f]  P(Δ<=0) %.3f  %s%s' % (
            b, n, 100 * delta, 100 * lo, 100 * hi, r['p_le0'], r['verdict'],
            ('  | sin 1 escena: [%+.2f, %+.2f], cambios de signo %d; más influyentes: %s' % (
                100 * r['jack_min'], 100 * r['jack_max'], r['jack_sign_flips'], r['most_influential'])) if jk else ''), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rr in (('variants.csv', rows), ('pairs.csv', pair_rows)):
        keys = sorted({k for r in rr for k in r}, key=lambda k: list(rr[0]).index(k) if k in rr[0] else 99)
        with open(OUT / name, 'w', newline='') as o:
            w = csv.DictWriter(o, fieldnames=keys); w.writeheader(); w.writerows(rr)
    summary['variants'] = rows
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    print('->', OUT)


if __name__ == '__main__':
    main()
