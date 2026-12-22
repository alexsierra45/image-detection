"""EXP-024 (entrega 3, plan §4): LightGBM rescoring with features from OTHER detectors (CHG-026). CPU only.

    python tools/exp024.py --target frcnn [--limit N] [--threads 8]
    python tools/exp024.py --target ens   [--limit N] [--threads 8]

Same protocol as EXP-021 (tools/exp021.py): label = TP of the evaluator's greedy matching of the candidates, gradient
boosted P(TP) with a monotone constraint on the candidate's own score, 5 folds grouped by val SCENE (early stopping
on 20 % of the training scenes), out-of-fold probabilities re-rank the SAME boxes (ties broken by the own score),
re-matched from scratch. Main estimate: mean over folds of the per-fold mAP@50 difference (one model per fold); the
pooled mAP mixes 5 calibrations and is secondary. Val is reused (it also chose the detectors): INTERNAL estimate.

Member features, for each candidate box and each member detector m (its saved val predictions):
  iou_m   best IoU with a box of m of the same class
  sb_m    score of that box (0 if iou_m < 0.1)
  s50_m   highest score of a same-class box of m with IoU >= 0.5 (0 if none)
  so50_m  highest score of an OTHER-class box of m with IoU >= 0.5 (0 if none)
  + n_agree (members with s50_m >= 0.05) and s50_mean (mean of s50_m).

--target frcnn  (the plan's EXP-024): candidates of EXP-021 (EXP-010 + NMS 0.5 + TTA, A1 score).
    S3  = EXP-021 set 3 (control of the factor, re-fitted here)
    S4  = S3 + member features of the YOLO models (EXP-005, 003, 030, 033, all with TTA)      <- one factor vs S3
    S5  = S4 + RT-DETR-L (EXP-035) as an extra witness
--target ens    (EXP-024b): candidates = the exported detections of the best ensemble EXP-029d.
    E1  = class, ensemble score (control of the technique: must keep the order)
    E2  = E1 + context (geometry, rank, neighbours, overlaps with other classes; the S3 context without views)
    E3  = E2 + member features of its 5 members                                                 <- one factor vs E2
    E4  = E3 + RT-DETR-L (EXP-035) as an extra witness (its boxes are not in the ensemble)
Outputs: experiments/exp024/<target>/{results.csv,summary.json,importance_*.csv}, preds/<stem>_e24<set>_val.npz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics  # noqa: E402
from exp021 import SET3, candidates, labels_of, parse_control, rescored  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, load_dets, save_dets, scene_of  # noqa: E402

CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLS]
FRCNN_STEM = 'EXP-010_frcnn_anch16_nms05_tta'
ENS_STEM = 'ens_e29_17b_y5_y3_y30_y33'
YOLO = {'y5': 'EXP-005_yolo11s_1024_nms05_tta', 'y3': 'EXP-003_yolo11m_nms05_tta',
        'y30': 'EXP-030_yolo11m_1024_nms05_tta', 'y33': 'EXP-033_yolo11l_1024_rot90_nms05_tta'}
ENS_MEMBERS = {'f17b': 'EXP-017b_frcnn_rot90_36ep_nms05_tta', **YOLO}
WITNESS = {'rtd': 'EXP-035_rtdetr_l_1024'}
CTX = ['log_area', 'area_rel', 'aspect', 'border', 'rank', 'n_img', 'n_neigh', 'iou_same', 'iou_other',
       'score_other', 'score_ratio_other']


def context(b, sc, l):
    """The geometry/context part of EXP-021's set 3 for already exported boxes (sorted by score)."""
    n = len(b)
    w, h = (b[:, 2] - b[:, 0]).clamp_min(1e-3), (b[:, 3] - b[:, 1]).clamp_min(1e-3)
    area = w * h
    F = {'log_area': torch.log(area), 'aspect': torch.maximum(w / h, h / w),
         'border': torch.stack([b[:, 0], b[:, 1], 640 - b[:, 2], 640 - b[:, 3]], 1).min(1).values,
         'rank': torch.argsort(torch.argsort(-sc)).float() / max(n, 1), 'n_img': torch.full((n,), float(n))}
    med = torch.zeros(n, dtype=b.dtype)
    for c in l.unique():
        m = l == c
        med[m] = area[m].median()
    F['area_rel'] = area / med.clamp_min(1e-3)
    if n:
        iou = box_iou(b, b)
        iou.fill_diagonal_(0)
        same = l[:, None] == l[None, :]
        F['n_neigh'] = (iou > 0.1).sum(1).to(b.dtype)
        F['iou_same'] = torch.where(same, iou, torch.zeros_like(iou)).max(1).values
        best_o, arg_o = torch.where(~same, iou, torch.zeros_like(iou)).max(1)
        F['iou_other'] = best_o
        F['score_other'] = torch.where(best_o > 0, sc[arg_o], torch.zeros_like(sc))
        F['score_ratio_other'] = sc / (F['score_other'] + 1e-3)
    else:
        for k in ('n_neigh', 'iou_same', 'iou_other', 'score_other', 'score_ratio_other'):
            F[k] = torch.zeros(0, dtype=b.dtype)
    return np.stack([F[c].numpy().astype(np.float32) for c in CTX], 1) if n else np.zeros((0, len(CTX)), np.float32)


def member_feats(b, l, mb, ms, ml):
    """(n, 4) iou_m, sb_m, s50_m, so50_m of candidates (b, l) against one member's boxes."""
    n = len(b)
    if not n or not len(mb):
        return np.zeros((n, 4), np.float32)
    iou = box_iou(b, mb)
    same = l[:, None] == ml[None, :]
    iou_s = torch.where(same, iou, torch.zeros_like(iou))
    best, arg = iou_s.max(1)
    sb = torch.where(best >= 0.1, ms[arg], torch.zeros_like(best))
    S = ms[None, :].expand_as(iou)
    s50 = torch.where(same & (iou >= 0.5), S, torch.zeros_like(S)).max(1).values
    so50 = torch.where(~same & (iou >= 0.5), S, torch.zeros_like(S)).max(1).values
    return torch.stack([best, sb, s50, so50], 1).numpy().astype(np.float32)


def all_member_feats(dets, files, members):
    """Columns and (N, 4M + 2) matrix of member features, rows in candidate order (files, then dets[f] order)."""
    srcs = {k: load_dets(PREDS_DIR / ('%s_val.npz' % s))[0] for k, s in members.items()}
    cols = [c + '_' + k for k in members for c in ('iou', 'sb', 's50', 'so50')] + ['n_agree', 's50_mean']
    rows = []
    for f in files:
        b, _, l = dets[f]
        b, l = torch.from_numpy(b), torch.from_numpy(l)
        per = [member_feats(b, l, *(torch.from_numpy(x) for x in srcs[k][f])) for k in members]
        M = np.concatenate(per, 1) if per else np.zeros((len(b), 0), np.float32)
        s50 = M[:, 2::4]
        rows.append(np.concatenate([M, (s50 >= 0.05).sum(1, keepdims=True).astype(np.float32),
                                    s50.mean(1, keepdims=True)], 1))
    return cols, np.concatenate(rows)


def folds(files, img):
    scenes = np.array([scene_of(f) for f in files])
    perm = np.random.default_rng(0).permutation(sorted(set(scenes)))       # same folds as EXP-021
    fold_of_scene = {s: i % 5 for i, s in enumerate(perm)}
    fold_img = np.array([fold_of_scene[s] for s in scenes])
    return scenes, fold_img, fold_img[img]


def oof_prob(X, y, img, scenes, fold_img, fold, cols, threads):
    import lightgbm as lgb
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=threads, verbose=-1, seed=0)
    oof, iters, imps = np.zeros(len(y)), [], np.zeros(X.shape[1])
    for k in range(5):
        tr, te = fold != k, fold == k
        tr_scenes = sorted({scenes[i] for i in np.flatnonzero(fold_img != k)})
        es = set(np.random.default_rng(k).permutation(tr_scenes)[: max(1, len(tr_scenes) // 5)].tolist())
        es_row = np.array([s in es for s in scenes])[img]
        fit, stop = tr & ~es_row, tr & es_row
        mono = [1 if c == 'score' else 0 for c in cols]
        dtr = lgb.Dataset(X[fit], y[fit], categorical_feature=[0], free_raw_data=False)
        dva = lgb.Dataset(X[stop], y[stop], categorical_feature=[0], reference=dtr)
        bst = lgb.train(dict(params, monotone_constraints=mono), dtr, num_boost_round=2000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[te] = bst.predict(X[te], num_iteration=bst.best_iteration)
        iters.append(int(bst.best_iteration)); imps += bst.feature_importance('gain')
    return oof, iters, imps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--target', choices=['frcnn', 'ens'], required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    gt = load_annotations()
    files = get_split(gt)['val']
    if a.limit:
        files = files[:a.limit]

    if a.target == 'frcnn':
        from exp019 import load_groups
        stem = FRCNN_STEM
        dets, feats = candidates(load_groups(files), files, parse_control('A1'))
        base_cols, Xb = list(SET3), np.concatenate(feats)
        c_y, X_y = all_member_feats(dets, files, YOLO)
        c_w, X_w = all_member_feats(dets, files, WITNESS)
        sets = [('S3', base_cols, Xb), ('S4', base_cols + c_y, np.concatenate([Xb, X_y], 1)),
                ('S5', base_cols + c_y + c_w, np.concatenate([Xb, X_y, X_w], 1))]
        pairs = [('S4', 'S3'), ('S5', 'S4')]
    else:
        stem = ENS_STEM
        d, _ = load_dets(PREDS_DIR / ('%s_val.npz' % ENS_STEM))
        dets = {f: d[f] for f in files}
        X1 = np.concatenate([np.stack([dets[f][2].astype(np.float32), dets[f][1].astype(np.float32)], 1) for f in files])
        Xc = np.concatenate([context(*(torch.from_numpy(x) for x in dets[f])) for f in files])
        c_m, X_m = all_member_feats(dets, files, ENS_MEMBERS)
        c_w, X_w = all_member_feats(dets, files, WITNESS)
        e1 = ['cls', 'score']
        sets = [('E1', e1, X1), ('E2', e1 + CTX, np.concatenate([X1, Xc], 1)),
                ('E3', e1 + CTX + c_m, np.concatenate([X1, Xc, X_m], 1)),
                ('E4', e1 + CTX + c_m + c_w, np.concatenate([X1, Xc, X_m, X_w], 1))]
        pairs = [('E3', 'E2'), ('E4', 'E3'), ('E2', 'E1')]

    n_per = [len(dets[f][1]) for f in files]
    img = np.concatenate([np.full(n, i) for i, n in enumerate(n_per)])
    y = labels_of(dets, gt, files)
    assert all(len(X) == len(y) for _, _, X in sets)
    m_ctrl = det_metrics.evaluate(dets, gt, files)
    rec_ctrl = det_metrics.match(dets, gt, files)
    print('%s control: mAP50 %.4f, %d candidates, %.2f %% positive' % (a.target, m_ctrl['mAP50'], len(y), 100 * y.mean()), flush=True)
    scenes, fold_img, fold = folds(files, img)
    ctrl = np.concatenate([dets[f][1] for f in files])
    out = EXP_DIR / 'exp024' / a.target
    out.mkdir(parents=True, exist_ok=True)
    rows, summary, fold_maps = [], {'target': a.target, 'stem': stem, 'control_mAP50': m_ctrl['mAP50'],
                                    'n_candidates': int(len(y)), 'positive_rate': float(y.mean()), 'sets': {}}, {}
    ctrl_folds = [det_metrics.metrics(rec_ctrl.subset(np.flatnonzero(fold_img == k)))['mAP50'] for k in range(5)]
    for name, cols, X in sets:
        oof, iters, imps = oof_prob(X, y, img, scenes, fold_img, fold, cols, a.threads)
        new = rescored(dets, files, 0.001 + 0.999 * (oof * (1 - 1e-4) + 1e-4 * ctrl))
        rec = det_metrics.match(new, gt, files)
        m = det_metrics.metrics(rec)
        fm = [det_metrics.metrics(rec.subset(np.flatnonzero(fold_img == k)))['mAP50'] for k in range(5)]
        fold_maps[name] = fm
        row = {'set': name, 'n_features': len(cols), **{k: m[k] for k in KEYS}, 'delta_vs_control': m['mAP50'] - m_ctrl['mAP50'],
               'mean_fold_delta_vs_control': float(np.mean(np.array(fm) - ctrl_folds)),
               'folds_improved_vs_control': int(sum(x > c for x, c in zip(fm, ctrl_folds))), 'best_iters': iters}
        rows.append(row)
        summary['sets'][name] = {'features': cols, 'fold_mAP50': fm, **{k: v for k, v in row.items() if k != 'set'}}
        print('%s (%d feats) mean fold Δ vs control %+.2f pp (%d/5) | pooled %.4f (Δ %+.2f)  mAcc %.4f mPrec %.4f mRec %.4f  %s' % (
            name, len(cols), 100 * row['mean_fold_delta_vs_control'], row['folds_improved_vs_control'], m['mAP50'],
            100 * row['delta_vs_control'], m['mean_accuracy'], m['mean_precision'], m['mean_recall'],
            ' '.join('%s %.4f' % (c, m['AP_' + c]) for c in CLS)), flush=True)
        with open(out / ('importance_%s.csv' % name), 'w', newline='') as o:
            w = csv.writer(o); w.writerow(['feature', 'gain'])
            for c, v in sorted(zip(cols, imps), key=lambda t: -t[1]):
                w.writerow([c, round(float(v), 1)])
        if not a.limit:
            save_dets(PREDS_DIR / ('%s_e24%s_val.npz' % (stem, name)), new, files)
    summary['pairs'] = {}
    for new_s, ref_s in pairs:
        d = np.array(fold_maps[new_s]) - np.array(fold_maps[ref_s])
        summary['pairs']['%s-%s' % (new_s, ref_s)] = {'fold_deltas': d.tolist(), 'mean': float(d.mean()), 'improved': int((d > 0).sum())}
        print('PAIR %s vs %s: mean fold Δ %+.2f pp, folds improved %d/5, per fold %s' % (
            new_s, ref_s, 100 * d.mean(), (d > 0).sum(), ' '.join('%+.2f' % (100 * x) for x in d)), flush=True)
    with open(out / 'results.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1, default=float)
    print('->', out)


if __name__ == '__main__':
    main()
