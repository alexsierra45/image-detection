"""EXP-019 / EXP-020 (entrega 3, plan §4): re-scoring of the 8-view TTA fusion with the grouped boxes FIXED. CPU only.

    python tools/exp019.py [--limit N] [--no-save]

Groups and fused coordinates come from fusion.group_features (identical to the fusion of the final model,
EXP-010 + NMS 0.5 + TTA); only the score of each group changes, then the same export cut (sort, <= 1500 per tile,
score >= 0.001). Per group: k = views present, vmax_v = best score of view v in the group, mean = sum_v vmax_v / k,
miou = mean pairwise IoU between the views' best boxes (1 when k = 1).

    A_hist  min(sum of ALL member scores / 8, 1)            the historical fusion (must reproduce 53.90)
    A1      sum_v vmax_v / 8                                one contribution per view and group (plan's A)
    B       A_hist, groups with k = 1 removed               (plan's B)
    C(a)    mean * (k/8)^a                                  a in {0, 0.5, 1, 1.5, 2}; C(1) == A1 (checked)
    D(a,b)  mean * (k/8)^a * miou^b                         b in {0.5, 1}
If the best C/D by val mAP@50 has a = 2 (edge of the grid), a in {3, 4} is added (rule fixed before running).

Selection: full val mAP@50, and an honest estimate by 2-fold cross-validation over val scenes (same folds as EXP-014:
choose a, b on one half, evaluate on the other). Saves the predictions of A1, B, best C and best D as
experiments/preds/EXP-010_frcnn_anch16_nms05_tta_e19{A1,B}_val.npz / _e20{C,D}_val.npz for tools/compare.py.
Outputs: experiments/exp019/variants.csv, summary.json, figures/alpha_beta.png.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import det_metrics  # noqa: E402
from fusion import cut, group_features  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, save_dets, scene_of  # noqa: E402

VIEWS_STEM = 'EXP-010_frcnn_anch16_nms05_tta_e3_views'
BASE = 'EXP-010_frcnn_anch16_nms05_tta'
OUT = EXP_DIR / 'exp019'
CLS = [CATEGORIES[c] for c in range(len(CATEGORIES))]
KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLS]
ALPHAS, BETAS, EXT = [0, 0.5, 1, 1.5, 2], [0, 0.5, 1], [3, 4]


def load_groups(files):
    z = np.load(PREDS_DIR / (VIEWS_STEM + '_val.npz'))
    vf = z['filenames'].tolist()
    img, boxes, scores, labels, view = z['image'], z['boxes'], z['scores'], z['labels'], z['view']
    order = np.argsort(img, kind='stable')
    bounds = np.searchsorted(img[order], np.arange(len(vf) + 1))
    want = set(files)
    groups = {}
    for i, f in enumerate(vf):
        if f in want:
            m = order[bounds[i]:bounds[i + 1]]
            groups[f] = group_features(torch.from_numpy(boxes[m]), torch.from_numpy(scores[m]),
                                       torch.from_numpy(labels[m].astype(np.int64)), torch.from_numpy(view[m]), 8, 0.5)
    return groups


def score_fn(name, a=None, b=None):
    def f(g):
        k = (g['vmax'] > 0).sum(1).float()
        mean = g['vmax'].sum(1) / k.clamp_min(1)
        if name == 'A_hist':
            return (g['sum_all'] / 8).clamp(max=1.0), None
        if name == 'A1':
            return g['vmax'].sum(1) / 8, None
        if name == 'B':
            return (g['sum_all'] / 8).clamp(max=1.0), k > 1
        s = mean * (k / 8) ** a
        if b:
            s = s * g['miou'].clamp(min=0) ** b
        return s, None
    return f


def dets_of(groups, files, fn):
    out = {}
    for f in files:
        g = groups[f]
        s, keep = fn(g)
        bb, ll = g['b'], g['l']
        if keep is not None:
            bb, s, ll = bb[keep], s[keep], ll[keep]
        cb, cs, cl = cut(bb, s, ll)
        out[f] = (cb.numpy().astype(np.float64), cs.numpy().astype(np.float64), cl.numpy().astype(np.int64))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--no-save', action='store_true')
    a = p.parse_args()
    gt = load_annotations()
    files = get_split(gt)['val']
    if a.limit:
        files = files[:a.limit]
    scenes = sorted({scene_of(f) for f in files})
    rng = np.random.default_rng(0)                   # same folds as tools/class_thresholds.py (EXP-014)
    half = set(rng.permutation(scenes)[: len(scenes) // 2].tolist())
    fold = np.array([scene_of(f) in half for f in files])
    folds = [np.flatnonzero(fold), np.flatnonzero(~fold)]
    groups = load_groups(files)
    print('groups: %d (%.0f per tile)' % (sum(len(g['l']) for g in groups.values()), np.mean([len(g['l']) for g in groups.values()])), flush=True)

    rows, recs, dets_cache = [], {}, {}

    def run(name, exp, fn, a_=None, b_=None):
        d = dets_of(groups, files, fn)
        rec = det_metrics.match(d, gt, files)
        m = det_metrics.metrics(rec)
        fm = [det_metrics.metrics(rec.subset(ix))['mAP50'] for ix in folds]
        row = {'variant': name, 'exp': exp, 'alpha': a_, 'beta': b_, **{k: m[k] for k in KEYS},
               'boxes_per_tile': m['n_det'] / len(files), 'mAP50_fold0': fm[0], 'mAP50_fold1': fm[1]}
        rows.append(row); recs[name] = rec; dets_cache[name] = d
        print('%-14s mAP50 %.4f  folds %.4f/%.4f  n_det %7d  mAcc %.4f mPrec %.4f  %s' % (
            name, m['mAP50'], fm[0], fm[1], m['n_det'], m['mean_accuracy'], m['mean_precision'],
            ' '.join('%s %.4f' % (c, m['AP_' + c]) for c in CLS)), flush=True)
        return row

    base = run('A_hist', 'EXP-019', score_fn('A_hist'))
    from xview_det import load_dets
    saved, _ = load_dets(PREDS_DIR / (BASE + '_e3_val.npz'))
    m_saved = det_metrics.evaluate(saved, gt, files)
    # the saved fusion ran on the GPU: float sums in another order -> mAP differs by ~1e-6 (same n_det); the CPU
    # A_hist is saved as _e19Ahist and is the paired control of the bootstraps
    assert abs(m_saved['mAP50'] - base['mAP50']) < 1e-4 and m_saved['n_det'] == base['n_det'], (m_saved['mAP50'], base['mAP50'])
    print('A_hist vs saved GPU fusion: mAP50 %.7f vs %.7f, %d vs %d det' % (base['mAP50'], m_saved['mAP50'], base['n_det'], m_saved['n_det']), flush=True)
    run('A1', 'EXP-019', score_fn('A1'))
    run('B', 'EXP-019', score_fn('B'))
    grid = [(al, be) for be in BETAS for al in ALPHAS]

    def name_of(al, be):
        return ('C(%g)' % al) if not be else ('D(%g,%g)' % (al, be))
    for al, be in grid:
        run(name_of(al, be), 'EXP-020', score_fn('CD', al, be), al, be)
    # C(1) must reproduce A1 (same scores up to float rounding)
    c1 = next(r for r in rows if r['variant'] == 'C(1)')
    a1 = next(r for r in rows if r['variant'] == 'A1')
    assert abs(c1['mAP50'] - a1['mAP50']) < 1e-4 and c1['n_det'] == a1['n_det'], (c1['mAP50'], a1['mAP50'])
    best = max((r for r in rows if r['exp'] == 'EXP-020'), key=lambda r: r['mAP50'])
    extended = False
    if best['alpha'] == max(ALPHAS):
        extended = True
        for al in EXT:
            for be in BETAS:
                run(name_of(al, be), 'EXP-020', score_fn('CD', al, be), al, be)
                grid.append((al, be))
    cand = [r for r in rows if r['exp'] == 'EXP-020']
    best_c = max((r for r in cand if not r['beta']), key=lambda r: r['mAP50'])
    best_d = max((r for r in cand if r['beta']), key=lambda r: r['mAP50'])
    # 2-fold CV over scenes: choose (alpha, beta) on one half, evaluate on the other
    cv = []
    for j in (0, 1):
        pick = max(cand, key=lambda r: r['mAP50_fold%d' % (1 - j)])
        cv.append({'fold': j, 'chosen_on_other': pick['variant'], 'mAP50': pick['mAP50_fold%d' % j],
                   'A_hist': base['mAP50_fold%d' % j], 'delta_vs_A_hist': pick['mAP50_fold%d' % j] - base['mAP50_fold%d' % j]})
    print('best C', best_c['variant'], '%.4f' % best_c['mAP50'], '| best D', best_d['variant'], '%.4f' % best_d['mAP50'])
    print('CV', json.dumps(cv), flush=True)
    # best per class (information for the Truck / Bus question of the plan)
    per_class = {c: max(cand, key=lambda r: r['AP_' + c])['variant'] for c in CLS}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'variants.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {'files': len(files), 'extended_alpha': extended, 'best_C': best_c['variant'], 'best_D': best_d['variant'],
               'cv': cv, 'best_per_class': per_class,
               'rows': {r['variant']: {k: r[k] for k in ('mAP50', 'n_det', 'mean_accuracy', 'mean_precision', 'mean_recall')} for r in rows}}
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    if not a.no_save and not a.limit:
        for tag, name in (('e19Ahist', 'A_hist'), ('e19A1', 'A1'), ('e19B', 'B'), ('e20C', best_c['variant']), ('e20D', best_d['variant'])):
            save_dets(PREDS_DIR / ('%s_%s_val.npz' % (BASE, tag)), dets_cache[name], files)
            print('saved', tag, '=', name, flush=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_theme import PALETTE, RC
    plt.rcParams.update(RC)
    (OUT / 'figures').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    als = sorted({r['alpha'] for r in cand})
    for j, be in enumerate(BETAS):
        r = {x['alpha']: x for x in cand if (x['beta'] or 0) == be}
        axes[0].plot(als, [100 * r[x]['mAP50'] if x in r else np.nan for x in als], '-o', ms=3, color=PALETTE[j], label='beta %g' % be)
    for name, ls in (('A_hist', '--'), ('B', ':')):
        axes[0].axhline(100 * next(x for x in rows if x['variant'] == name)['mAP50'], color='grey', ls=ls, lw=0.9, label=name)
    axes[0].set_xlabel('alpha (weight of k/8)'); axes[0].set_ylabel('val mAP@50 (%)'); axes[0].legend(fontsize=7)
    axes[0].set_title('score = mean conf x (k/8)^alpha x mIoU^beta', fontsize=9)
    rc = {x['alpha']: x for x in cand if not x['beta']}
    for j, c in enumerate(CLS):
        axes[1].plot(als, [100 * (rc[x]['AP_' + c] - base['AP_' + c]) for x in als], '-o', ms=3, color=PALETTE[j], label=c)
    axes[1].axhline(0, color='grey', lw=0.6)
    axes[1].set_xlabel('alpha (beta = 0)'); axes[1].set_ylabel('Δ AP vs A_hist (pp)'); axes[1].legend(fontsize=7)
    axes[1].set_title('per class', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'alpha_beta.png', dpi=150); plt.close(fig)
    print('->', OUT)


if __name__ == '__main__':
    main()
