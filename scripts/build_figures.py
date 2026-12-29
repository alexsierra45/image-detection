"""Curated figures of a delivery, redrawn from experiments/ (read-only) with plot_utils (CHG-008).

    python scripts/build_figures.py reports/delivery_01

figure_specs.yaml: list of {id, type, select, options, layout, caption_es, caption_slides_es}. Types:
  dataset        boxes per class + box-size distribution (train split)
  losses         train (dashed) / val (solid) loss per epoch; select: {runs: [{model: key, label}]}  (one panel each)
  map_curves     val mAP@50 per epoch;                       select: {runs: [...]}
  metric_bars    the 4 challenge metrics per model;          select: {runs: [...]}
  class_ap       AP@50 per class per model;                  select: {runs: [...]}
  pr_curves      per-class PR curves of one model;           select: {model: key}
  confusion      detection confusion matrix with BACKGROUND; select: {model: key}, options: {conf: threshold}
  conf_sweep     4 metrics vs export confidence;             select: {model: key}  (experiments/infer/<run>_sweep.csv)
  examples       val tiles with GT and detections;           select: {model: key, n: 2}, options: {conf}
  (final report, CHG-032; paths relative to the repo root, so they may point to ../image-recognition)
  forest         paired differences with 95 % CI;            select: {items: [{label, path, delta: [field...], lo: [...], hi: [...]}]},
                                                             options: {scale, xlabel, title}
  keras_curves   Keras train / val loss and accuracy;        select: {runs: [{path: .../history/<run>.json, label}]}
  matrix         row-normalised confusion matrix from json;  select: {path, field: [...], classes: [...] | classes_field: [...]},
                                                             options: {title}
delivery.yaml `imports: [{prefix, path}]` (final report, DEC-014; CHG-032): the figures and captions of an earlier
delivery are copied read-only as figures/<prefix>-<id>.png and \\figcaption{<prefix>-<id>}.
Model keys resolve through delivery.yaml `models`. A figure whose runs are missing is drawn as a placeholder
and logged in figure_log.md, so the bundle can be built before every job has finished.
"""
import csv
import os
import re
import shutil
import sys

import numpy as np
import yaml

import plot_style as ps
import project_paths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import plot_utils as pu  # noqa: E402

EXP = os.path.join(ROOT, 'experiments')


def have_run(run_id):
    return os.path.exists(os.path.join(EXP, 'history', run_id + '.json'))


def runs_of(spec, models):
    out = []
    for r in spec['select']['runs']:
        rid = models.get(r['model'], r['model'])
        out.append((rid, r.get('label', rid)))
    return out


def placeholder(spec, missing):
    fig, ax = ps.new_figure(spec.get('layout', 'full'))
    ax.text(0.5, 0.5, 'pending: %s' % ', '.join(missing), ha='center', va='center', color=ps.GREY, transform=ax.transAxes)
    ax.set_axis_off()
    return fig, {'criterion': 'pending', 'included': [], 'omitted': missing, 'note': ''}


def fig_dataset(spec, models, gt, split):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    _, counts, _ = pu.plot_dataset(gt, split['train'], axes)
    axes[0].set_title('boxes per class (train split)'); axes[1].set_title('box size per class')
    fig.tight_layout()
    return fig, {'criterion': 'train split (DEC-002)', 'included': 'all %d train tiles' % len(split['train']), 'omitted': []}


def fig_losses(spec, models, gt, split):
    import matplotlib.pyplot as plt
    rs = runs_of(spec, models)
    ok = [(r, l) for r, l in rs if have_run(r)]
    if not ok:
        return placeholder(spec, [r for r, _ in rs])
    fig, axes = plt.subplots(1, len(ok), figsize=(3.3 * len(ok), 3.0), squeeze=False)
    for ax, (r, l), col in zip(axes[0], ok, ps.PALETTE):
        pu.plot_losses(r, ax=ax, label='', color=col)
        ax.set_title(l, fontsize=9); ax.legend(['train', 'val'], fontsize=7)
    fig.tight_layout()
    return fig, {'criterion': 'runs listed in figure_specs', 'included': [r for r, _ in ok], 'omitted': [r for r, l in rs if (r, l) not in ok]}


def fig_map_curves(spec, models, gt, split):
    rs = runs_of(spec, models)
    ok = [(r, l) for r, l in rs if have_run(r)]
    if not ok:
        return placeholder(spec, [r for r, _ in rs])
    fig, ax = ps.new_figure(spec.get('layout', 'full'))
    for (r, l), col in zip(ok, ps.PALETTE):
        pu.plot_map_curve(r, ax=ax, label=l, color=col)
    ax.set_title(spec.get('options', {}).get('title', 'validation mAP@50 per epoch'))
    return fig, {'criterion': 'runs listed in figure_specs', 'included': [r for r, _ in ok], 'omitted': [r for r, l in rs if (r, l) not in ok]}


def _rows(rs):
    rows = pu.run_rows()      # experiments.csv + inference variants (CHG-017)
    ok = [(r, l) for r, l in rs if r in rows]
    return [rows[r] for r, _ in ok], [l for _, l in ok], [r for r, _ in rs if r not in rows]


def fig_metric_bars(spec, models, gt, split):
    rows, labels, missing = _rows(runs_of(spec, models))
    if not rows:
        return placeholder(spec, missing)
    fig, ax = ps.new_figure(spec.get('layout', 'full'))
    pu.plot_metric_bars(rows, labels, ax=ax)
    ax.set_title(spec.get('options', {}).get('title', 'detection metrics on validation'))
    return fig, {'criterion': 'runs listed in figure_specs', 'included': [r['id'] for r in rows], 'omitted': missing}


def fig_class_ap(spec, models, gt, split):
    rows, labels, missing = _rows(runs_of(spec, models))
    if not rows:
        return placeholder(spec, missing)
    fig, ax = ps.new_figure(spec.get('layout', 'full'))
    pu.plot_class_ap(rows, labels, ax=ax)
    ax.set_title(spec.get('options', {}).get('title', 'AP@50 per class (validation)'))
    return fig, {'criterion': 'runs listed in figure_specs', 'included': [r['id'] for r in rows], 'omitted': missing}


def _one(spec, models):
    return models.get(spec['select']['model'], spec['select']['model'])


def fig_pr_curves(spec, models, gt, split):
    rid = _one(spec, models)
    if not os.path.exists(os.path.join(EXP, 'preds', rid + '_val.npz')):
        return placeholder(spec, [rid])
    fig, ax = ps.new_figure(spec.get('layout', 'half'))
    pu.plot_pr_curves(pu.val_records(rid, gt), ax=ax, title=spec.get('options', {}).get('title'))
    return fig, {'criterion': 'model in figure_specs', 'included': [rid], 'omitted': []}


def fig_confusion(spec, models, gt, split):
    import det_metrics
    rid = _one(spec, models)
    if not os.path.exists(os.path.join(EXP, 'preds', rid + '_val.npz')):
        return placeholder(spec, [rid])
    conf = spec.get('options', {}).get('conf', 0.0)
    m = det_metrics.metrics(pu.val_records(rid, gt).filter(conf))
    fig, ax = ps.new_figure(spec.get('layout', 'half'), 1.15)
    pu.plot_confusion(m['confusion'], ax=ax, title=spec.get('options', {}).get('title'))
    return fig, {'criterion': 'model in figure_specs, detections with conf >= %g' % conf, 'included': [rid], 'omitted': []}


def fig_conf_sweep(spec, models, gt, split):
    rid = _one(spec, models)
    p = os.path.join(EXP, 'infer', rid + '_sweep.csv')
    if not os.path.exists(p):
        return placeholder(spec, [rid + ' (infer_sweep)'])
    rows = list(csv.DictReader(open(p)))
    fig, ax = ps.new_figure(spec.get('layout', 'full'))
    pu.plot_conf_sweep(rows, ax=ax)
    ax.set_title(spec.get('options', {}).get('title', 'detection metrics vs export confidence'))
    return fig, {'criterion': 'tools/infer_sweep.py on the val detections', 'included': [rid], 'omitted': []}


def fig_examples(spec, models, gt, split):
    import matplotlib.pyplot as plt
    from xview_det import load_dets
    rid = _one(spec, models)
    p = os.path.join(EXP, 'preds', rid + '_val.npz')
    if not os.path.exists(p):
        return placeholder(spec, [rid])
    dets, files = load_dets(p)
    n = spec['select'].get('n', 2)
    rng = np.random.default_rng(spec['select'].get('seed', 0))     # fixed, model-independent choice of tiles
    chosen = sorted(rng.choice(len(files), n, replace=False))
    conf = spec.get('options', {}).get('conf', 0.25)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8))
    for ax, i in zip(np.atleast_1d(axes), chosen):
        f = files[i]
        pu.plot_detections(f, dets[f], gt[f], conf=conf, ax=ax, title='%s (%d GT)' % (os.path.basename(f)[:18], len(gt[f]['labels'])))
    fig.tight_layout()
    return fig, {'criterion': 'val tiles drawn with a fixed seed; detections with conf >= %g' % conf,
                 'included': [files[i] for i in chosen], 'omitted': []}


def _jget(path, field):
    import json
    v = json.load(open(os.path.normpath(os.path.join(ROOT, path)), encoding='utf-8'))
    for k in field:
        v = v[k] if not isinstance(v, list) else v[int(k)]
    return v


def fig_forest(spec, models, gt, split):
    """Horizontal 95 % CI of paired differences (bootstrap), one row per item, top to bottom in spec order."""
    opt = spec.get('options', {})
    scale = opt.get('scale', 100.0)
    items = spec['select']['items']
    rows, missing = [], []
    for it in items:
        try:
            rows.append((it['label'], *(scale * float(_jget(it['path'], it[k])) for k in ('delta', 'lo', 'hi'))))
        except (OSError, KeyError, IndexError):
            missing.append(it['label'])
    if not rows:
        return placeholder(spec, missing)
    fig, ax = ps.new_figure(spec.get('layout', 'full'), height_scale=max(0.6, 0.16 * len(rows) + 0.35))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, lo, hi) in zip(y, rows):
        col = ps.PALETTE[0] if lo > 0 else (ps.PALETTE[7] if hi < 0 else ps.GREY)
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.2, solid_capstyle='round')
        ax.plot([d], [yi], 'o', color=col, ms=5)
        ax.text(hi, yi + 0.18, ' %+.2f' % d, fontsize=7, color=ps.INK2, va='bottom', ha='left')
    ax.axvline(0, color=ps.INK2, lw=0.8, ls='--')
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(opt.get('xlabel', 'difference (pp), 95 % CI'))
    if opt.get('title'):
        ax.set_title(opt['title'])
    fig.tight_layout()
    return fig, {'criterion': 'pairs listed in figure_specs (CI excluding 0: colour; else grey)',
                 'included': [r[0] for r in rows], 'omitted': missing}


def fig_keras_curves(spec, models, gt, split):
    """Loss and accuracy per epoch of Keras runs (history json of image-recognition): train dashed, val solid."""
    import json
    import matplotlib.pyplot as plt
    runs = spec['select']['runs']
    ok = [r for r in runs if os.path.exists(os.path.normpath(os.path.join(ROOT, r['path'])))]
    if not ok:
        return placeholder(spec, [r['label'] for r in runs])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    for r, col in zip(ok, ps.PALETTE * 3):
        h = json.load(open(os.path.normpath(os.path.join(ROOT, r['path'])), encoding='utf-8'))['history']
        ep = np.arange(1, len(h['loss']) + 1)
        for ax, k in zip(axes, ('loss', 'accuracy')):
            ax.plot(ep, h[k], '--', color=col, lw=1)
            if 'val_' + k in h:
                ax.plot(ep, h['val_' + k], '-', color=col, lw=1.4, label=r['label'])
    axes[0].set(xlabel='epoch', ylabel='loss', title='loss (train dashed, val solid)')
    axes[1].set(xlabel='epoch', ylabel='accuracy', title='accuracy (train dashed, val solid)')
    if any('val_loss' in json.load(open(os.path.normpath(os.path.join(ROOT, r['path']))))['history'] for r in ok):
        axes[1].legend(fontsize=7)
    fig.tight_layout()
    return fig, {'criterion': 'runs listed in figure_specs', 'included': [r['label'] for r in ok],
                 'omitted': [r['label'] for r in runs if r not in ok]}


def fig_matrix(spec, models, gt, split):
    """Row-normalised confusion matrix (annotation x prediction) read from a json."""
    sel = spec['select']
    try:
        cm = np.asarray(_jget(sel['path'], sel['field']), dtype=float)
    except OSError:
        return placeholder(spec, [sel['path']])
    classes = sel.get('classes') or list(_jget(sel['path'], sel['classes_field']))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1e-12)
    fig, ax = ps.new_figure('full', height_scale=1.9)
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=7); ax.set_yticklabels(classes, fontsize=7)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cmn[i, j] >= 0.005:
                ax.text(j, i, '%.2f' % cmn[i, j], ha='center', va='center', fontsize=5.5,
                        color='white' if cmn[i, j] > 0.5 else ps.INK)
    ax.set_xlabel('prediction'); ax.set_ylabel('annotation'); ax.grid(False)
    if spec.get('options', {}).get('title'):
        ax.set_title(spec['options']['title'])
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    return fig, {'criterion': 'json %s' % sel['path'], 'included': '%d x %d, %d samples' % (len(classes), len(classes), int(cm.sum())),
                 'omitted': []}


TYPES = {'dataset': fig_dataset, 'losses': fig_losses, 'map_curves': fig_map_curves, 'metric_bars': fig_metric_bars,
         'class_ap': fig_class_ap, 'pr_curves': fig_pr_curves, 'confusion': fig_confusion, 'conf_sweep': fig_conf_sweep,
         'examples': fig_examples, 'forest': fig_forest, 'keras_curves': fig_keras_curves, 'matrix': fig_matrix}


def tex(s):
    for a, b in [('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_')]:
        s = s.replace(a, b)
    return s.replace('×', r'$\times$').replace('≥', r'$\geq$')


def main(delivery_dir):
    from xview_det import get_split, load_annotations
    cfg = yaml.safe_load(open(os.path.join(delivery_dir, 'delivery.yaml'), encoding='utf-8'))
    specs = yaml.safe_load(open(os.path.join(delivery_dir, 'figure_specs.yaml'), encoding='utf-8'))
    models = cfg.get('models', {})
    fig_dir = os.path.join(project_paths.delivery_root(delivery_dir), 'figures')
    gen_dir = os.path.join(project_paths.delivery_root(delivery_dir), 'generated')
    shutil.rmtree(fig_dir, ignore_errors=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(gen_dir, exist_ok=True)
    gt = load_annotations()
    split = get_split(gt)
    ps.apply()
    log = ['# Figure log (generated by scripts/build_figures.py)', '']
    captions = ['% >>> ARCHIVO GENERADO por scripts/build_figures.py. Se sobrescribe siempre (se carga desde results_macros.tex). <<<',
                r'\renewcommand{\figcaption}[1]{\ifcsname figcap@#1\endcsname\csname figcap@#1\endcsname\else\textcolor{red}{\textbf{[??caption \detokenize{#1}]}}\fi}',
                r'\providecommand{\figcaptionshort}[1]{\ifcsname figcapshort@#1\endcsname\csname figcapshort@#1\endcsname\else\figcaption{#1}\fi}']
    pending = []
    for spec in specs:
        fig, info = TYPES[spec['type']](spec, models, gt, split)
        fig.savefig(os.path.join(fig_dir, '%s.png' % spec['id']), dpi=ps.DPI)
        ps.plt.close(fig)
        if info['criterion'] == 'pending':
            pending.append(spec['id'])
        captions.append(r'\expandafter\def\csname figcap@%s\endcsname{%s}' % (spec['id'], tex(spec['caption_es'])))
        if spec.get('caption_slides_es'):
            captions.append(r'\expandafter\def\csname figcapshort@%s\endcsname{%s}' % (spec['id'], tex(spec['caption_slides_es'])))
        log += ['## %s (%s)' % (spec['id'], spec['type']), '- Criterion: %s' % info['criterion'],
                '- Included: %s' % (', '.join(info['included']) if isinstance(info['included'], list) else info['included']),
                '- Omitted: %s' % (', '.join(info['omitted']) if info['omitted'] else 'none'), '']
    cap_re = re.compile(r'^\\expandafter\\def\\csname (figcap|figcapshort)@([A-Za-z0-9_-]+)\\endcsname(\{.*\})\s*$')
    for imp in cfg.get('imports', []):
        src = os.path.normpath(os.path.join(ROOT, imp['path']))
        figs = sorted(f for f in os.listdir(os.path.join(src, 'figures')) if f.endswith('.png'))
        for f in figs:
            shutil.copyfile(os.path.join(src, 'figures', f), os.path.join(fig_dir, '%s-%s' % (imp['prefix'], f)))
        n = 0
        for line in open(os.path.join(src, 'generated', 'figure_captions.tex'), encoding='utf-8'):
            m = cap_re.match(line)
            if m:
                captions.append(r'\expandafter\def\csname %s@%s-%s\endcsname%s' % (m.group(1), imp['prefix'], m.group(2), m.group(3)))
                n += 1
        log += ['## imported from %s (prefix %s): %s' % (imp['path'], imp['prefix'], ', '.join(figs)), '']
        print('import %-6s %d figures, %d captions' % (imp['prefix'], len(figs), n))
    with open(os.path.join(gen_dir, 'figure_captions.tex'), 'w', encoding='utf-8') as ofs:
        ofs.write('\n'.join(captions) + '\n')
    with open(os.path.join(delivery_dir, 'figure_log.md'), 'w', encoding='utf-8') as ofs:
        ofs.write('\n'.join(log))
    print('%d figures -> %s' % (len(specs), fig_dir))
    if pending:
        print('PENDIENTE (marcador, faltan runs): %s' % ', '.join(pending))


if __name__ == '__main__':
    main(sys.argv[1])
