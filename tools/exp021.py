"""EXP-021 (entrega 3, plan §4): learn to rank the detections (LightGBM rescoring). CPU only.

    python tools/exp021.py [--control A_hist] [--limit N] [--threads 8]

Candidates: the detections exported by the CONTROL scoring of EXP-019/020 (same grouped boxes of the final model,
EXP-010 + NMS 0.5 + TTA). Label: TP of the evaluator's matching of those detections (IoU > 0.5, greedy by score).
A gradient-boosted classifier estimates P(TP); the detections are re-ranked by it, cut like the export (<= 1500 per
tile, score >= 0.001) and RE-MATCHED from scratch (a duplicate can become the first hit of an object).

Feature sets (cumulative):
  1  class, control score
  2  + k (views), mean / std / max / min of the per-view best scores, sum of all member scores, mean pairwise IoU
  3  + log area, area / median area of the class (in the image's candidates), aspect ratio, distance to the tile
     border, rank of the box in its tile, candidates in the tile, neighbours with IoU > 0.1, best IoU with another
     box of the same class and of another class, score of that best other-class box, score / best other-class score

P(TP) is constrained to be non-decreasing in the control score (LightGBM monotone constraint) and ties are broken
by the control score, so set 1 must keep the per-class order of the control (sanity check).

Validation: 5 folds grouped by val SCENE; for each fold the model (and the early-stopping round) is fitted ONLY on the
other 4 folds (early stopping on 20 % of the training scenes); out-of-fold probabilities score every val detection.
Main estimate: mean over folds of the per-fold mAP@50 difference (inside a fold ONE model ranks the detections);
the pooled mAP over all folds mixes 5 differently calibrated models and is reported only as secondary.
The 768 val tiles are reused (they also chose EXP-010, NMS, TTA): the estimate is INTERNAL (stated in the LOGBOOK).
Outputs: experiments/exp021/{results.csv,summary.json,importance_*.csv}, preds/EXP-010_frcnn_anch16_nms05_tta_e21S{1,2,3}_val.npz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics  # noqa: E402
from exp019 import load_groups, score_fn  # noqa: E402
from fusion import cut  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, save_dets, scene_of  # noqa: E402

OUT = EXP_DIR / 'exp021'
BASE = 'EXP-010_frcnn_anch16_nms05_tta'
CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLS]
SET1 = ['cls', 'score']
SET2 = SET1 + ['k', 'v_mean', 'v_std', 'v_max', 'v_min', 'sum_all', 'miou']
SET3 = SET2 + ['log_area', 'area_rel', 'aspect', 'border', 'rank', 'n_img', 'n_neigh', 'iou_same', 'iou_other',
               'score_other', 'score_ratio_other']


def parse_control(name):
    if name in ('A_hist', 'A1', 'B'):
        return score_fn(name)
    if name.startswith('C('):
        return score_fn('CD', float(name[2:-1]), None)
    a, b = name[2:-1].split(',')
    return score_fn('CD', float(a), float(b))


def candidates(groups, files, fn):
    """Exported detections of the control + their features, per tile in `files` order."""
    dets, feats = {}, []
    for i, f in enumerate(files):
        g = groups[f]
        s, keep = fn(g)
        sel = torch.arange(len(s)) if keep is None else torch.nonzero(keep).squeeze(1)
        order = torch.argsort(s[sel], descending=True)[:1500]
        order = sel[order]
        order = order[s[order] >= 0.001]
        b, sc, l = g['b'][order], s[order], g['l'][order]
        vm = g['vmax'][order]
        present = vm > 0
        k = present.sum(1).float()
        vmean = vm.sum(1) / k.clamp_min(1)
        vstd = torch.sqrt(((vm - vmean[:, None]) ** 2 * present).sum(1) / k.clamp_min(1))
        vmin = torch.where(present, vm, torch.full_like(vm, 2.0)).min(1).values
        w, h = (b[:, 2] - b[:, 0]).clamp_min(1e-3), (b[:, 3] - b[:, 1]).clamp_min(1e-3)
        area = w * h
        n = len(b)
        F = {'cls': l.float(), 'score': sc, 'k': k, 'v_mean': vmean, 'v_std': vstd, 'v_max': vm.max(1).values,
             'v_min': vmin, 'sum_all': g['sum_all'][order], 'miou': g['miou'][order], 'log_area': torch.log(area),
             'aspect': torch.maximum(w / h, h / w),
             'border': torch.stack([b[:, 0], b[:, 1], 640 - b[:, 2], 640 - b[:, 3]], 1).min(1).values,
             'rank': torch.arange(n, dtype=torch.float32) / max(n, 1), 'n_img': torch.full((n,), float(n))}
        med = torch.zeros(n)
        for c in l.unique():
            m = l == c
            med[m] = area[m].median()
        F['area_rel'] = area / med.clamp_min(1e-3)
        if n:
            from torchvision.ops import box_iou
            iou = box_iou(b, b)
            iou.fill_diagonal_(0)
            same = l[:, None] == l[None, :]
            F['n_neigh'] = (iou > 0.1).sum(1).float()
            F['iou_same'] = torch.where(same, iou, torch.zeros_like(iou)).max(1).values
            io = torch.where(~same, iou, torch.zeros_like(iou))
            best_o, arg_o = io.max(1)
            F['iou_other'] = best_o
            F['score_other'] = torch.where(best_o > 0, sc[arg_o], torch.zeros_like(sc))
            F['score_ratio_other'] = sc / (F['score_other'] + 1e-3)
        else:
            for kk in ('n_neigh', 'iou_same', 'iou_other', 'score_other', 'score_ratio_other'):
                F[kk] = torch.zeros(0)
        dets[f] = (b.numpy().astype(np.float64), sc.numpy().astype(np.float64), l.numpy().astype(np.int64))
        feats.append(np.stack([F[c].numpy().astype(np.float32) for c in SET3], 1) if n else np.zeros((0, len(SET3)), np.float32))
    return dets, feats


def labels_of(dets, gt, files):
    """TP flag per candidate, aligned with dets[f] order (evaluator's greedy matching)."""
    from exp018 import analyse
    D, _ = analyse(dets, gt, files)
    return D['tp'].astype(np.int8)


def rescored(dets, files, prob):
    out, off = {}, 0
    for f in files:
        b, s, l = dets[f]
        p = torch.from_numpy(prob[off:off + len(s)].astype(np.float32)); off += len(s)
        cb, cs, cl = cut(torch.from_numpy(b), p.double(), torch.from_numpy(l))
        out[f] = (cb.numpy(), cs.numpy(), cl.numpy())
    return out


def main():
    import lightgbm as lgb
    p = argparse.ArgumentParser()
    p.add_argument('--control', default=None, help='EXP-019/020 variant (default: best of experiments/exp019/summary.json)')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    if a.control is None:
        s19 = json.load(open(EXP_DIR / 'exp019' / 'summary.json'))
        a.control = max(s19['rows'], key=lambda k: s19['rows'][k]['mAP50'])
    gt = load_annotations()
    files = get_split(gt)['val']
    if a.limit:
        files = files[:a.limit]
    groups = load_groups(files)
    dets, feats = candidates(groups, files, parse_control(a.control))
    X = np.concatenate(feats)
    img = np.concatenate([np.full(len(f), i) for i, f in enumerate(feats)])
    y = labels_of(dets, gt, files)
    assert len(y) == len(X)
    m_ctrl = det_metrics.evaluate(dets, gt, files)
    print('control %s: mAP50 %.4f, %d candidates, %.2f %% positive' % (a.control, m_ctrl['mAP50'], len(y), 100 * y.mean()), flush=True)

    scenes = np.array([scene_of(f) for f in files])
    uniq = sorted(set(scenes))
    rng = np.random.default_rng(0)
    perm = rng.permutation(uniq)
    fold_of_scene = {s: i % 5 for i, s in enumerate(perm)}
    fold_img = np.array([fold_of_scene[s] for s in scenes])
    fold = fold_img[img]
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=a.threads, verbose=-1, seed=0)
    rows, summary = [], {'control': a.control, 'control_mAP50': m_ctrl['mAP50'], 'n_candidates': int(len(y)),
                         'positive_rate': float(y.mean()), 'folds': 5, 'sets': {}}
    files_idx = {f: i for i, f in enumerate(files)}
    rec_ctrl = det_metrics.match(dets, gt, files)
    for name, cols in (('S1', SET1), ('S2', SET2), ('S3', SET3)):
        ci = [SET3.index(c) for c in cols]
        oof = np.zeros(len(y))
        best_iters, imps = [], np.zeros(len(cols))
        for k in range(5):
            tr, te = fold != k, fold == k
            # early stopping on 20 % of the TRAINING scenes
            tr_scenes = sorted({scenes[i] for i in np.flatnonzero(fold_img != k)})
            es = set(np.random.default_rng(k).permutation(tr_scenes)[: max(1, len(tr_scenes) // 5)].tolist())
            es_img = np.array([scenes[i] in es for i in range(len(files))])
            es_row = es_img[img]
            fit, stop = tr & ~es_row, tr & es_row
            mono = [1 if c == 'score' else 0 for c in cols]     # P(TP) non-decreasing in the detector score
            dtr = lgb.Dataset(X[fit][:, ci], y[fit], categorical_feature=[0], free_raw_data=False)
            dva = lgb.Dataset(X[stop][:, ci], y[stop], categorical_feature=[0], reference=dtr)
            bst = lgb.train(dict(params, monotone_constraints=mono), dtr, num_boost_round=2000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
            oof[te] = bst.predict(X[te][:, ci], num_iteration=bst.best_iteration)
            best_iters.append(int(bst.best_iteration)); imps += bst.feature_importance('gain')
        # tie-break by the control score (LightGBM outputs are piecewise constant): order inside ties = control order
        ctrl = np.concatenate([dets[f][1] for f in files])
        # mapped to [0.001, 1]: the candidate set and n_det stay those of the control, only the order changes
        new = rescored(dets, files, 0.001 + 0.999 * (oof * (1 - 1e-4) + 1e-4 * ctrl))
        rec = det_metrics.match(new, gt, files)
        m = det_metrics.metrics(rec)
        fm = []
        for k in range(5):
            ix = np.flatnonzero(fold_img == k)
            fm.append((det_metrics.metrics(rec.subset(ix))['mAP50'], det_metrics.metrics(rec_ctrl.subset(ix))['mAP50']))
        row = {'set': name, 'n_features': len(cols), **{kk: m[kk] for kk in KEYS},
               'delta_mAP50': m['mAP50'] - m_ctrl['mAP50'],
               'mean_fold_delta': float(np.mean([x - y_ for x, y_ in fm])),
               'folds_improved': int(sum(x > y_ for x, y_ in fm)), 'best_iters': best_iters}
        rows.append(row)
        summary['sets'][name] = {'features': cols, 'fold_mAP50_new_vs_control': fm, **{kk: row[kk] for kk in row if kk != 'set'}}
        print('%s mean fold Δ %+.2f pp | pooled mAP50 %.4f (Δ %+.2f pp, folds improved %d/5)  mAcc %.4f mPrec %.4f mRec %.4f n_det %d  %s' % (
            name, 100 * row['mean_fold_delta'], m['mAP50'], 100 * row['delta_mAP50'], row['folds_improved'], m['mean_accuracy'], m['mean_precision'],
            m['mean_recall'], m['n_det'], ' '.join('%s %.4f' % (c, m['AP_' + c]) for c in CLS)), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / ('importance_%s.csv' % name), 'w', newline='') as o:
            w = csv.writer(o); w.writerow(['feature', 'gain'])
            for c, v in sorted(zip(cols, imps), key=lambda t: -t[1]):
                w.writerow([c, round(float(v), 1)])
        if not a.limit:
            save_dets(PREDS_DIR / ('%s_e21%s_val.npz' % (BASE, name)), new, files)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'results.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    if not a.limit:   # the control's exported detections, for tools/compare.py
        save_dets(PREDS_DIR / ('%s_e21ctrl_val.npz' % BASE), dets, files)
    print('->', OUT)
    del files_idx


if __name__ == '__main__':
    main()
