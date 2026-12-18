"""EXP-014: one export confidence threshold per class, tuned on saved val detections (no GPU, no re-matching).

    python tools/class_thresholds.py <run_id> [<run_id> ...]

Why per class: Mean Precision / Mean Recall are sklearn macro averages over the 4 classes + BACKGROUND, and AP is
per class, so a class with mostly false positives (Truck) can take a higher threshold than Small car. Mean Accuracy
is the plain accuracy TP / (TP + FP + FN) over all detections.

All 4 metrics are rebuilt in closed form from per-class counts (TP, detections, GT) and the truncated per-class AP,
so the full grid (|T|^4 combinations) is a broadcast, not a loop. The closed form is checked against
det_metrics.metrics() on the chosen thresholds.

Objectives (the leaderboard ranking rule is not known for sure, so both are reported):
- mean4:     maximise the mean of the 4 metrics.
- map_guard: maximise the mean of Acc / Prec / Rec subject to mAP@50 >= mAP@50(conf 0.001) - 1 pp.
Each is compared with the best single global threshold under the same objective.

Honest estimate: 2-fold cross-validation over val SCENES (tune on half A, evaluate on half B and vice versa), since
tuning 4 thresholds and scoring on the same images is optimistic. Thresholds are applied after the max_det 1500 cut
of the exported detections (with thresholds >= 0.05 max_det practically never binds).
Writes experiments/infer/<run_id>_classthr.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import det_metrics  # noqa: E402
from det_metrics import calc_ap, pr_curve  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, load_annotations, load_dets, scene_of  # noqa: E402

T = np.array([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 1.01])  # 1.01 = drop class
KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall']
MAP_GUARD_PP = 0.01
N_CLS = len(CATEGORIES)


def class_tables(rec):
    """Per class c and threshold t: TP, detections, AP of the detections with conf >= t. Arrays (N_CLS, |T|)."""
    tp = np.zeros((N_CLS, len(T))); det = np.zeros((N_CLS, len(T))); ap = np.zeros((N_CLS, len(T)))
    for j, t in enumerate(T):
        r = rec.filter(t)
        for c in range(N_CLS):
            m = r.cls == c
            tp[c, j], det[c, j] = r.tp[m].sum(), m.sum()
            ap[c, j] = calc_ap(*pr_curve(r, c)[:2])
    return tp, det, ap, rec.n_gt.sum(0).astype(float)


def grid_metrics(tp, det, ap, gt):
    """The 4 metrics for every threshold combination: arrays of shape (|T|,)*N_CLS (sklearn macro semantics)."""
    n = len(T)
    sh = lambda c: [n if k == c else 1 for k in range(N_CLS)]   # noqa: E731
    TP = [tp[c].reshape(sh(c)) for c in range(N_CLS)]
    DET = [det[c].reshape(sh(c)) for c in range(N_CLS)]
    AP = [ap[c].reshape(sh(c)) for c in range(N_CLS)]
    tp_s, det_s = sum(TP), sum(DET)
    fp, fn = det_s - tp_s, gt.sum() - tp_s
    mAP = sum(AP) / N_CLS
    acc = tp_s / np.maximum(tp_s + fp + fn, 1)
    # labels present = classes with GT or detections, + BACKGROUND if any FP or FN. zero_division = 1.
    prec_sum, rec_sum, n_lab = 0.0, 0.0, 0.0
    for c in range(N_CLS):
        present = (gt[c] > 0) | (DET[c] > 0)
        prec_sum = prec_sum + np.where(present, np.where(DET[c] > 0, TP[c] / np.maximum(DET[c], 1), 1.0), 0.0)
        rec_sum = rec_sum + np.where(present, (TP[c] / gt[c]) if gt[c] > 0 else 1.0, 0.0)
        n_lab = n_lab + present
    bg = (fp > 0) | (fn > 0)
    prec_sum = prec_sum + np.where(bg, np.where(fn > 0, 0.0, 1.0), 0.0)   # predicted BG = FN, never correct
    rec_sum = rec_sum + np.where(bg, np.where(fp > 0, 0.0, 1.0), 0.0)     # true BG = FP, never predicted BG
    n_lab = n_lab + bg
    full = lambda a: np.broadcast_to(a, (n,) * N_CLS)   # noqa: E731
    return {'mAP50': full(mAP), 'mean_accuracy': full(acc),
            'mean_precision': full(prec_sum / n_lab), 'mean_recall': full(rec_sum / n_lab)}


def choose(G, objective, ref_map):
    """Best per-class index tuple and best global index under `objective`."""
    if objective == 'mean4':
        score = sum(G[k] for k in KEYS) / 4
    else:
        score = np.where(G['mAP50'] >= ref_map - MAP_GUARD_PP, sum(G[k] for k in KEYS[1:]) / 3, -np.inf)
    idx = np.unravel_index(np.argmax(score), score.shape)
    diag = np.array([score[(j,) * N_CLS] for j in range(len(T))])
    return tuple(int(i) for i in idx), int(np.argmax(diag))


def at(G, idx):
    return {k: float(G[k][idx]) for k in KEYS}


def main():
    gt = load_annotations()
    for run_id in sys.argv[1:]:
        dets, files = load_dets(PREDS_DIR / (run_id + '_val.npz'))
        rec = det_metrics.match(dets, gt, files).filter(0.0, 1500)
        tab = class_tables(rec)
        G = grid_metrics(*tab)
        ref_map = float(G['mAP50'][(0,) * N_CLS])                     # conf 0.001 everywhere
        # 2 folds over scenes (fixed seed)
        scenes = sorted({scene_of(f) for f in files})
        rng = np.random.default_rng(0)
        half = set(rng.permutation(scenes)[: len(scenes) // 2].tolist())
        fold = np.array([scene_of(f) in half for f in files])
        folds = [np.flatnonzero(fold), np.flatnonzero(~fold)]
        Gf = [grid_metrics(*class_tables(rec.subset(ix))) for ix in folds]
        out = {'run_id': run_id, 'thresholds_grid': T.tolist(), 'ref_conf0001': at(G, (0,) * N_CLS), 'objectives': {}}
        for obj in ['mean4', 'map_guard']:
            idx, g = choose(G, obj, ref_map)
            thr = {CATEGORIES[c]: float(T[idx[c]]) for c in range(N_CLS)}
            # closed form == det_metrics.metrics on the chosen per-class thresholds
            keep = rec.conf >= np.array([T[idx[c]] for c in range(N_CLS)])[rec.cls]
            chk = det_metrics.metrics(det_metrics.Records(rec.image[keep], rec.cls[keep], rec.conf[keep], rec.tp[keep], rec.n_gt))
            for k in KEYS:
                assert abs(chk[k] - G[k][idx]) < 1e-9, (k, chk[k], G[k][idx])
            cv = []
            for a, b in [(0, 1), (1, 0)]:
                ia, ga = choose(Gf[a], obj, float(Gf[a]['mAP50'][(0,) * N_CLS]))
                cv.append({'per_class': at(Gf[b], ia), 'global': at(Gf[b], (ga,) * N_CLS),
                           'thr_per_class': [float(T[i]) for i in ia], 'thr_global': float(T[ga])})
            out['objectives'][obj] = {
                'per_class_thr': thr, 'per_class': at(G, idx), 'n_det': int(keep.sum()),
                'global_thr': float(T[g]), 'global': at(G, (g,) * N_CLS),
                'cv2_scene_folds': cv,
                'cv2_mean': {m: {k: float(np.mean([f[m][k] for f in cv])) for k in KEYS} for m in ['per_class', 'global']}}
            o = out['objectives'][obj]
            print('%s %-9s per-class %s -> %s | global %.3f -> %s | CV per-class %s vs global %s' % (
                run_id, obj, thr, {k: round(v, 4) for k, v in o['per_class'].items()}, o['global_thr'],
                {k: round(v, 4) for k, v in o['global'].items()},
                {k: round(v, 4) for k, v in o['cv2_mean']['per_class'].items()},
                {k: round(v, 4) for k, v in o['cv2_mean']['global'].items()}), flush=True)
        p = EXP_DIR / 'infer' / (run_id + '_classthr.json')
        p.parent.mkdir(exist_ok=True)
        json.dump(out, open(p, 'w'), indent=1)
        print('->', p)


if __name__ == '__main__':
    main()
