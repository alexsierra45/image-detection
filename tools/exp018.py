"""EXP-018 (entrega 3, plan §3): where the AP of the final model is lost. CPU only, from saved val predictions.

    python tools/exp018.py [--stems s1 s2 ...] [--views STEM] [--limit N]

Default stems (experiments/preds/<stem>_val.npz):
    EXP-010_frcnn_anch16                 EXP-010, second-stage NMS 0.7 (where the 2026-12-16 diagnosis was made)
    EXP-010_frcnn_anch16_nms05           + NMS 0.5
    EXP-010_frcnn_anch16_nms05_tta_e3    + TTA (final model, DEC-009; predictions of job 1428037)
--views: per-view predictions of the final model (CHG-018) for the TTA audit.
Outputs: experiments/exp018/ (json/csv per stem, tta_*.csv, summary.json) and experiments/exp018/figures/*.png.

1) Ranking per class: PR curve with the evaluator's matching (det_metrics), operating points at conf 0.001 / 0.25 /
   0.4, and the false positives (by type) ranked above the first detection that reaches 50 / 75 / 90 % recall.
2) Error taxonomy. Definitions of TIDE [R14] with t_f = 0.5 (foreground) and t_b = 0.1 (background), IoU with the
   evaluator's +1 px convention (det_metrics._iou_matrix). Each FP (detection not matched by the evaluator's greedy
   matching) gets the FIRST category that applies (priority is ours):
     1 duplicate       IoU > 0.5 with a GT of its class (taken by a higher-scored detection; also the evaluator's
                       argmax quirk: its best GT is taken while another same-class GT > 0.5 is free, counted apart)
     2 classification  IoU > 0.5 with a GT of another class
     3 localisation    0.1 <= IoU <= 0.5 with a GT of its class
     4 combined        0.1 <= IoU <= 0.5 with a GT of another class (wrong class and badly placed)
     5 background      IoU < 0.1 with every GT
   Missed GT at an export threshold: 'other class' (a detection of another class with IoU > 0.5), 'poor
   localisation' (a same-class detection with 0.1 <= IoU <= 0.5) or 'no detection'.
3) Impact: the FPs of each category are removed (separately) and the detections are re-matched and re-evaluated from
   scratch (det_metrics.match). Idealised references: all FPs removed, and the original TPs ranked first (score + 1).
   These use the ground truth: diagnosis only; the gains are not additive.
4) TTA audit (final model): the fusion is recomputed from the per-view predictions with fusion.fuse_groups (checked
   identical to the saved fused predictions), so each fused box has k = number of views that found it. Per class and
   k: detections, precision, matched objects and objects that ONLY a k = 1 box recovers (no other same-class box with
   IoU > 0.5). Repeated within bins of the mean per-view confidence, to see whether consensus (k) carries signal
   beyond confidence.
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
from det_metrics import IOU_THR, Records, _iou_matrix  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR  # noqa: E402
from xview_det import CATEGORIES, get_split, load_annotations, load_dets, scene_of  # noqa: E402

STEMS = ['EXP-010_frcnn_anch16', 'EXP-010_frcnn_anch16_nms05', 'EXP-010_frcnn_anch16_nms05_tta_e3']
VIEWS_STEM = 'EXP-010_frcnn_anch16_nms05_tta_e3_views'
FINAL = STEMS[-1]
LABELS = {'EXP-010_frcnn_anch16': 'NMS 0.7', 'EXP-010_frcnn_anch16_nms05': 'NMS 0.5',
          'EXP-010_frcnn_anch16_nms05_tta_e3': 'NMS 0.5 + TTA (final)'}
CATS = ['tp', 'duplicate', 'classification', 'localisation', 'combined', 'background']
FP_CATS = CATS[1:]
MISS = ['other class', 'poor localisation', 'no detection']
T_B = 0.1
OPS = [0.001, 0.25, 0.4]
RECALLS = [0.5, 0.75, 0.9]
NCLS = len(CATEGORIES)
CLS = [CATEGORIES[c] for c in range(NCLS)]
OUT = EXP_DIR / 'exp018'


# ---------------------------------------------------------------------------------------------------------- analysis
def analyse(dets, gt, files):
    """Per detection: image, cls, conf, tp, cat (index in CATS), quirk; per GT: image, cls, matched det conf
    (-1 if never matched), best same-class IoU and best other-class IoU among detections above each OPS threshold."""
    D = {k: [] for k in ('image', 'cls', 'conf', 'tp', 'cat', 'quirk', 'idx')}
    G = {k: [] for k in ('image', 'cls', 'mconf')}
    for t in OPS:
        G['same_%g' % t], G['other_%g' % t] = [], []
    for i, f in enumerate(files):
        b, s, l = dets.get(f, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        gb, gl = gt[f]['boxes'].astype(float), gt[f]['labels']
        n, ng = len(b), len(gb)
        tp = np.zeros(n, bool); quirk = np.zeros(n, bool); gt_det = np.full(ng, -1)
        iou = _iou_matrix(b.astype(float), gb) if n and ng else np.zeros((n, ng))
        for c in range(NCLS):
            m = np.flatnonzero(l == c)
            gc = np.flatnonzero(gl == c)
            if not len(m) or not len(gc):
                continue
            m = m[np.argsort(-s[m])]                 # same (quicksort) order as det_metrics.match
            sub = iou[np.ix_(m, gc)]
            best, arg = sub.max(1), sub.argmax(1)
            used = np.zeros(len(gc), bool)
            for k in np.flatnonzero(best > IOU_THR):
                if not used[arg[k]]:
                    used[arg[k]] = True; tp[m[k]] = True; gt_det[gc[arg[k]]] = m[k]
            # argmax quirk: FP whose best GT is taken while another same-class GT with IoU > 0.5 stays unmatched
            for k in np.flatnonzero((best > IOU_THR) & ~tp[m]):
                quirk[m[k]] = bool(((sub[k] > IOU_THR) & (gt_det[gc] < 0)).any())
        cat = np.zeros(n, np.int8)
        if n:
            same = l[:, None] == gl[None, :] if ng else np.zeros((n, 0), bool)
            sb = np.where(same, iou, 0).max(1) if ng else np.zeros(n)
            ob = np.where(~same, iou, 0).max(1) if ng else np.zeros(n)
            cat[:] = 5
            cat[ob >= T_B] = 4
            cat[sb >= T_B] = 3
            cat[ob > IOU_THR] = 2
            cat[sb > IOU_THR] = 1
            cat[tp] = 0
        D['image'].append(np.full(n, i)); D['cls'].append(l.astype(int)); D['conf'].append(s.astype(float))
        D['tp'].append(tp); D['cat'].append(cat); D['quirk'].append(quirk); D['idx'].append(np.arange(n))
        G['image'].append(np.full(ng, i)); G['cls'].append(gl.astype(int))
        G['mconf'].append(np.where(gt_det >= 0, s[np.maximum(gt_det, 0)] if n else -1, -1.0))
        for t in OPS:
            ok = (s >= t)[:, None] if n else np.zeros((0, 1), bool)
            M = np.where(ok, iou, 0) if n and ng else np.zeros((n, ng))
            sameg = (l[:, None] == gl[None, :]) if n and ng else np.zeros((n, ng), bool)
            G['same_%g' % t].append(np.where(sameg, M, 0).max(0) if n else np.zeros(ng))
            G['other_%g' % t].append(np.where(~sameg, M, 0).max(0) if n else np.zeros(ng))
    D = {k: np.concatenate(v) for k, v in D.items()}
    G = {k: np.concatenate(v) for k, v in G.items()}
    return D, G


def n_gt_matrix(gt, files):
    n = np.zeros((len(files), NCLS), np.int64)
    for i, f in enumerate(files):
        n[i] = np.bincount(gt[f]['labels'].astype(int), minlength=NCLS)
    return n


def ranking(D, ngt):
    out = {}
    for c in range(NCLS):
        m = np.flatnonzero(D['cls'] == c)
        o = m[np.argsort(-D['conf'][m])]
        tp, cat, conf = D['tp'][o], D['cat'][o], D['conf'][o]
        ctp = np.cumsum(tp); n = ngt[:, c].sum()
        rec, prec = ctp / n, ctp / np.arange(1, len(o) + 1)
        r = {'n_gt': int(n), 'n_det': int(len(o)), 'AP': float(det_metrics.calc_ap(rec, prec)),
             'max_recall': float(rec[-1]) if len(rec) else 0.0, 'ops': {}, 'to_recall': {}}
        for t in OPS:
            k = int((conf >= t).sum())
            r['ops'][str(t)] = {'n_det': k, 'recall': float(ctp[k - 1] / n) if k else 0.0,
                                'precision': float(ctp[k - 1] / k) if k else 1.0}
        for R in RECALLS:
            hit = np.flatnonzero(rec >= R)
            if not len(hit):
                r['to_recall'][str(R)] = None
                continue
            j = hit[0]
            fp_cat = cat[:j + 1][~tp[:j + 1]]
            r['to_recall'][str(R)] = {'rank': int(j + 1), 'conf': float(conf[j]), 'n_fp': int((~tp[:j + 1]).sum()),
                                      'fp_by_type': {FP_CATS[q - 1]: int((fp_cat == q).sum()) for q in range(1, 6)}}
        out[CLS[c]] = r
    return out


def errors(D, G):
    out = {'fp': {}, 'missed': {}, 'quirk': int(D['quirk'].sum())}
    for t in OPS:
        keep = D['conf'] >= t
        out['fp'][str(t)] = {CLS[c]: {name: int(((D['cls'] == c) & keep & (D['cat'] == q)).sum())
                                      for q, name in enumerate(CATS)} for c in range(NCLS)}
        missed = G['mconf'] < t
        kind = np.where(G['other_%g' % t] > IOU_THR, 0, np.where(G['same_%g' % t] >= T_B, 1, 2))
        out['missed'][str(t)] = {CLS[c]: {'n_gt': int((G['cls'] == c).sum()),
                                          **{MISS[q]: int(((G['cls'] == c) & missed & (kind == q)).sum()) for q in range(3)}}
                                 for c in range(NCLS)}
    return out


def dets_where(dets, files, D, keep):
    """Subset of the detections (keep aligned with D rows) as a dets dict."""
    out = {}
    for i, f in enumerate(files):
        b, s, l = dets.get(f, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        m = D['idx'][(D['image'] == i) & keep]
        out[f] = (b[m], s[m], l[m])
    return out


def impact(dets, gt, files, D):
    keys = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLS]
    row = lambda name, d: {'variant': name, **{k: det_metrics.evaluate(d, gt, files)[k] for k in keys}}  # noqa: E731
    rows = [row('original', dets)]
    for q, name in enumerate(CATS):
        if q:
            rows.append(row('without ' + name, dets_where(dets, files, D, D['cat'] != q)))
    rows.append(row('without all FP', dets_where(dets, files, D, D['tp'])))
    # TP first: original TPs get score + 1 (their relative order is kept), then re-matched from scratch
    first = {}
    for i, f in enumerate(files):
        b, s, l = dets.get(f, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        sel = (D['image'] == i) & D['tp']
        s2 = s.astype(float).copy(); s2[D['idx'][sel]] += 1.0
        first[f] = (b, s2, l)
    rows.append(row('TP first (oracle)', first))
    return rows


# ---------------------------------------------------------------------------------------------------------- TTA audit
def regroup(files, limit_files):
    from fusion import fuse_groups
    z = np.load(PREDS_DIR / (VIEWS_STEM + '_val.npz'))
    vf = z['filenames'].tolist()
    img, boxes, scores, labels, view = z['image'], z['boxes'], z['scores'], z['labels'], z['view']
    order = np.argsort(img, kind='stable')
    bounds = np.searchsorted(img[order], np.arange(len(vf) + 1))
    dets, feat = {}, {}
    for i, f in enumerate(vf):
        if f not in limit_files:
            continue
        m = order[bounds[i]:bounds[i + 1]]
        g = fuse_groups(torch.from_numpy(boxes[m]), torch.from_numpy(scores[m]), torch.from_numpy(labels[m].astype(np.int64)),
                        torch.from_numpy(view[m]), 8, 0.5, 1500, 0.001)
        dets[f] = (g['b'].numpy().astype(np.float64), g['s'].numpy().astype(np.float64), g['l'].numpy().astype(np.int64))
        feat[f] = (g['k'].numpy(), g['n'].numpy(), g['vconf'].numpy())
    return dets, feat


def tta_audit(dets, feat, gt, files, D):
    k = np.concatenate([feat[f][0] for f in files]); vconf = np.concatenate([feat[f][2] for f in files])
    # exclusive objects of k = 1 boxes: TP with k = 1 and no other same-class box (any k) with IoU > 0.5 to its GT
    excl = np.zeros(len(k), bool)
    off = np.r_[0, np.cumsum([len(dets[f][1]) for f in files])]
    for i, f in enumerate(files):
        b, s, l = dets[f]
        rows = np.arange(off[i], off[i + 1])
        cand = rows[D['tp'][rows] & (k[rows] == 1)]
        if not len(cand):
            continue
        gb, gl = gt[f]['boxes'].astype(float), gt[f]['labels']
        iou_dd = _iou_matrix(b[cand - off[i]].astype(float), b.astype(float))   # boxes vs all boxes of the image
        iou_dg = _iou_matrix(b[cand - off[i]].astype(float), gb)
        for j, r in enumerate(cand):
            g = np.argmax(np.where(gl == l[r - off[i]], iou_dg[j], -1))      # its GT (best same-class IoU)
            others = (l == l[r - off[i]]) & (np.arange(len(l)) != r - off[i])
            iou_og = _iou_matrix(b[others].astype(float), gb[g:g + 1]).ravel() if others.any() else np.zeros(0)
            excl[r] = not (iou_og > IOU_THR).any()
    rows = []
    for c in list(range(NCLS)) + [None]:
        mc = np.ones(len(k), bool) if c is None else D['cls'] == c
        for kk in range(1, 9):
            m = mc & (k == kk)
            rows.append({'class': 'all' if c is None else CLS[c], 'k': kk, 'n_det': int(m.sum()),
                         'tp': int(D['tp'][m].sum()), 'precision': float(D['tp'][m].mean()) if m.any() else None,
                         'exclusive_objects': int(excl[m].sum()) if kk == 1 else None,
                         'mean_score': float(D['conf'][m].mean()) if m.any() else None})
    bins = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.01]
    brows = []
    for c in list(range(NCLS)) + [None]:
        mc = np.ones(len(k), bool) if c is None else D['cls'] == c
        for lo, hi in zip(bins[:-1], bins[1:]):
            for kk in range(1, 9):
                m = mc & (vconf >= lo) & (vconf < hi) & (k == kk)
                brows.append({'class': 'all' if c is None else CLS[c], 'vconf_lo': lo, 'vconf_hi': min(hi, 1.0), 'k': kk,
                              'n_det': int(m.sum()), 'precision': float(D['tp'][m].mean()) if m.sum() >= 30 else None})
    return rows, brows, k, vconf, excl


# ---------------------------------------------------------------------------------------------------------- figures
def figures(res, D_final, G_final, dets_final, gt, files, tta_rows, tta_bins, figdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from plot_theme import PALETTE, RC
    from plot_utils import CLASS_COLORS
    from xview_det import load_geoimage
    plt.rcParams.update(RC)
    figdir.mkdir(parents=True, exist_ok=True)
    TYPE_COL = dict(zip(FP_CATS, PALETTE[:5]))

    # 1) PR per class with operating points
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for c, ax in enumerate(axes):
        m = np.flatnonzero(D_final['cls'] == c)
        o = m[np.argsort(-D_final['conf'][m])]
        tp = D_final['tp'][o]; ctp = np.cumsum(tp); n = res[FINAL]['ranking'][CLS[c]]['n_gt']
        ax.plot(ctp / n, ctp / np.arange(1, len(o) + 1), color=CLASS_COLORS[CLS[c]], lw=1.4)
        for t, mk in zip(OPS, ['o', 's', '^']):
            p = res[FINAL]['ranking'][CLS[c]]['ops'][str(t)]
            ax.plot(p['recall'], p['precision'], mk, color='black', ms=6, mfc='white', label='conf %g' % t)
        ax.set_title('%s (AP %.3f)' % (CLS[c], res[FINAL]['ranking'][CLS[c]]['AP']), fontsize=9)
        ax.set_xlabel('recall'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('precision'); axes[0].legend(fontsize=7, loc='lower left')
    fig.tight_layout(); fig.savefig(figdir / 'pr_operating_points.png', dpi=150); plt.close(fig)

    # 2) FP types per class: all (conf >= 0.001), conf >= 0.25, and ranked above 50 % recall
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [('all FP (conf >= 0.001)', {cl: res[FINAL]['errors']['fp']['0.001'][cl] for cl in CLS}),
              ('FP with conf >= 0.25', {cl: res[FINAL]['errors']['fp']['0.25'][cl] for cl in CLS}),
              ('FP ranked above 50 % recall', {cl: (res[FINAL]['ranking'][cl]['to_recall']['0.5'] or {'fp_by_type': dict.fromkeys(FP_CATS, 0)})['fp_by_type'] for cl in CLS})]
    for ax, (title, d) in zip(axes, panels):
        bottom = np.zeros(NCLS)
        for t in FP_CATS:
            v = np.array([d[cl][t] for cl in CLS], float)
            ax.bar(CLS, v, bottom=bottom, color=TYPE_COL[t], label=t); bottom += v
        ax.set_title(title, fontsize=9); ax.set_ylabel('false positives')
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figdir / 'fp_types.png', dpi=150); plt.close(fig)

    # 3) FP types across the three inference variants (does the NMS 0.7 diagnosis still hold?)
    allres = {st: json.load(open(OUT / (st + '_diag.json'))) for st in STEMS if (OUT / (st + '_diag.json')).exists()}
    allres.update(res)        # the other variants may have run in separate jobs (their *_diag.json)
    allres = {st: allres[st] for st in STEMS if st in allres}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.8 / len(allres)
    for j, stem in enumerate(allres):
        v = [sum(allres[stem]['errors']['fp']['0.001'][cl][t] for cl in CLS) for t in FP_CATS]
        ax.bar(np.arange(5) + (j - (len(allres) - 1) / 2) * w, v, w, color=PALETTE[j], label=LABELS.get(stem, stem))
    ax.set_xticks(range(5)); ax.set_xticklabels(FP_CATS); ax.set_ylabel('false positives (conf >= 0.001)')
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figdir / 'fp_types_variants.png', dpi=150); plt.close(fig)

    # 4) Impact on AP of removing each FP type (final model)
    imp = res[FINAL]['impact']; base = imp[0]
    names = [r['variant'] for r in imp[1:]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.16
    for j, cl in enumerate(CLS + ['mAP']):
        key = 'mAP50' if cl == 'mAP' else 'AP_' + cl
        v = [100 * (r[key] - base[key]) for r in imp[1:]]
        ax.bar(np.arange(len(names)) + (j - 2) * w, v, w, color=PALETTE[j] if cl != 'mAP' else 'black', label=cl)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace('without ', 'w/o ') for n in names], fontsize=7, rotation=15)
    ax.set_ylabel('Δ AP (pp)'); ax.legend(fontsize=7, ncol=5); ax.axhline(0, color='grey', lw=0.6)
    fig.tight_layout(); fig.savefig(figdir / 'impact.png', dpi=150); plt.close(fig)

    # 5) TTA audit: precision by k per class, and precision by k inside confidence bins (all classes)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for c, cl in enumerate(CLS + ['all']):
        r = [x for x in tta_rows if x['class'] == cl]
        axes[0].plot([x['k'] for x in r], [x['precision'] if x['precision'] is not None else np.nan for x in r], '-o', ms=3,
                     color=PALETTE[c] if cl != 'all' else 'black', label=cl)
    axes[0].set_xlabel('k = views that found the box'); axes[0].set_ylabel('precision'); axes[0].legend(fontsize=7)
    axes[0].set_title('precision by number of views', fontsize=9)
    los = sorted({x['vconf_lo'] for x in tta_bins})
    for j, lo in enumerate(los):
        r = [x for x in tta_bins if x['class'] == 'all' and x['vconf_lo'] == lo]
        axes[1].plot([x['k'] for x in r], [x['precision'] if x['precision'] is not None else np.nan for x in r], '-o', ms=3,
                     color=PALETTE[j % len(PALETTE)], label='mean view conf [%g, %g)' % (lo, r[0]['vconf_hi']))
    axes[1].set_xlabel('k'); axes[1].set_ylabel('precision'); axes[1].legend(fontsize=6)
    axes[1].set_title('same confidence, more views (bins with >= 30 boxes)', fontsize=9)
    fig.tight_layout(); fig.savefig(figdir / 'tta_views.png', dpi=150); plt.close(fig)

    # 6) Visual examples: FP types (conf >= 0.25) and missed Truck/Bus (conf >= 0.25), different scenes
    rng = np.random.default_rng(0)
    rows_spec = [(t, np.flatnonzero((D_final['cat'] == q) & (D_final['conf'] >= 0.25))) for q, t in enumerate(CATS) if q]
    gmiss = np.flatnonzero((G_final['mconf'] < 0.25) & np.isin(G_final['cls'], [1, 2]))
    ncol = 6
    fig, axes = plt.subplots(len(rows_spec) + 1, ncol, figsize=(2 * ncol, 2.1 * (len(rows_spec) + 1)))
    gt_off = np.r_[0, np.cumsum([len(gt[f]['labels']) for f in files])]

    def pick(idx, img_of):
        idx = idx.copy()
        rng.shuffle(idx)
        out, seen = [], set()
        for r in idx:
            sc = scene_of(files[img_of[r]])
            if sc not in seen:
                seen.add(sc); out.append(r)
            if len(out) == ncol:
                break
        return out

    def crop(ax, f, box, color, text):
        im = load_geoimage(f)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        half = max(48, 0.75 * max(box[2] - box[0], box[3] - box[1]))
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(im.shape[1], cx + half), min(im.shape[0], cy + half)
        ax.imshow(im); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_axis_off()
        for (a, b_, c_, d), lab in zip(gt[f]['boxes'], gt[f]['labels']):
            ax.add_patch(Rectangle((a, b_), c_ - a, d - b_, fill=False, lw=0.8, ec='white', ls='--'))
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, lw=1.4, ec=color))
        ax.set_title(text, fontsize=6)

    for ri, (t, idx) in enumerate(rows_spec):
        sel = pick(idx, D_final['image'])
        for ci in range(ncol):
            ax = axes[ri, ci]; ax.set_axis_off()
            if ci >= len(sel):
                continue
            r = sel[ci]; f = files[D_final['image'][r]]
            b = dets_final[f][0][D_final['idx'][r]]
            crop(ax, f, b, CLASS_COLORS[CLS[D_final['cls'][r]]], '%s: %s %.2f\n%s' % (t, CLS[D_final['cls'][r]], D_final['conf'][r], scene_of(f)))
    sel = pick(gmiss, G_final['image'])
    for ci in range(ncol):
        ax = axes[-1, ci]; ax.set_axis_off()
        if ci >= len(sel):
            continue
        r = sel[ci]; i = G_final['image'][r]; f = files[i]
        b = gt[f]['boxes'][r - gt_off[i]]
        crop(ax, f, b, 'red', 'missed %s (best conf %.2f)\n%s' % (CLS[G_final['cls'][r]], max(G_final['mconf'][r], 0), scene_of(f)))
    fig.tight_layout(); fig.savefig(figdir / 'examples.png', dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stems', nargs='+', default=STEMS)
    p.add_argument('--limit', type=int, default=0, help='first N val tiles only (smoke test)')
    p.add_argument('--no-figures', action='store_true')
    a = p.parse_args()
    gt = load_annotations()
    files = get_split(gt)['val']
    if a.limit:
        files = files[:a.limit]
    ngt = n_gt_matrix(gt, files)
    OUT.mkdir(parents=True, exist_ok=True)
    res, keep = {}, {}
    for stem in a.stems:
        dets, f_all = load_dets(PREDS_DIR / (stem + '_val.npz'))
        assert set(files) <= set(f_all), stem
        D, G = analyse(dets, gt, files)
        # consistency with the official evaluator
        m_off = det_metrics.metrics(det_metrics.match(dets, gt, files))
        m_own = det_metrics.metrics(Records(D['image'], D['cls'], D['conf'], D['tp'].astype(float), ngt))
        assert abs(m_off['mAP50'] - m_own['mAP50']) < 1e-9, (m_off['mAP50'], m_own['mAP50'])
        res[stem] = {'mAP50': m_off['mAP50'], 'n_det': m_off['n_det'], 'ranking': ranking(D, ngt), 'errors': errors(D, G),
                     'impact': impact(dets, gt, files, D)}
        keep[stem] = (dets, D, G)
        print(stem, 'mAP50 %.4f' % m_off['mAP50'], json.dumps(res[stem]['errors']['fp']['0.001']), flush=True)
        for r in res[stem]['impact']:
            print('  %-28s mAP50 %.4f  %s' % (r['variant'], r['mAP50'], ' '.join('%s %.4f' % (c, r['AP_' + c]) for c in CLS)), flush=True)
        with open(OUT / (stem + '_impact.csv'), 'w', newline='') as o:
            w = csv.DictWriter(o, fieldnames=list(res[stem]['impact'][0])); w.writeheader(); w.writerows(res[stem]['impact'])
        json.dump({k: v for k, v in res[stem].items() if k != 'impact'}, open(OUT / (stem + '_diag.json'), 'w'), indent=1)

    tta = None
    if FINAL in keep:
        dets_saved, D, G = keep[FINAL]
        dets_re, feat = regroup(files, set(files))
        m_re = det_metrics.evaluate(dets_re, gt, files)
        n_re = sum(len(dets_re[f][1]) for f in files)
        print('regrouped fusion: mAP50 %.4f, %d det (saved: %.4f, %d)' % (m_re['mAP50'], n_re, res[FINAL]['mAP50'], res[FINAL]['n_det']), flush=True)
        Dr, _ = analyse(dets_re, gt, files)
        tta_rows, tta_bins, k, vconf, excl = tta_audit(dets_re, feat, gt, files, Dr)
        for name, rows in (('tta_by_k.csv', tta_rows), ('tta_by_k_conf.csv', tta_bins)):
            with open(OUT / name, 'w', newline='') as o:
                w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        # what removing k = 1 boxes would cost, re-evaluated from scratch (preview of EXP-019 B)
        no1 = dets_where(dets_re, files, Dr, k > 1)
        m_no1 = det_metrics.evaluate(no1, gt, files)
        tta = {'regrouped_mAP50': m_re['mAP50'], 'regrouped_n_det': n_re,
               'k_hist': np.bincount(k, minlength=9)[1:].tolist(),
               'tp_by_k': [int(Dr['tp'][k == kk].sum()) for kk in range(1, 9)],
               'exclusive_objects_k1': {CLS[c]: int(excl[(Dr['cls'] == c)].sum()) for c in range(NCLS)},
               'without_k1': {kk: m_no1[kk] for kk in ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLS]}}
        print('TTA', json.dumps(tta), flush=True)
        if not a.no_figures:
            figures(res, D, G, dets_saved, gt, files, tta_rows, tta_bins, OUT / 'figures')
    summary = {'files': len(files), 'stems': {s: {'mAP50': r['mAP50'], 'n_det': r['n_det']} for s, r in res.items()}, 'tta': tta}
    name = 'summary.json' if set(a.stems) == set(STEMS) else 'summary_%s.json' % '+'.join(a.stems)
    json.dump(summary, open(OUT / name, 'w'), indent=1, default=float)
    print('->', OUT)


if __name__ == '__main__':
    main()
