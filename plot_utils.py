"""Plots shared by the notebook and the delivery figures (CHG-008). Style: plot_theme.py; English labels.

Every function draws on a given matplotlib Axes (or creates a figure) and returns it, so the notebook shows them
inline and scripts/build_figures.py saves them as PNG.
"""
import csv
import json
from pathlib import Path

import numpy as np

from plot_theme import GREY, INK2, PALETTE

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'
CLASS_NAMES = ['Small car', 'Bus', 'Truck', 'Building']
CLASS_COLORS = dict(zip(CLASS_NAMES, PALETTE))
METRIC_LABELS = {'mAP50': 'mAP@50', 'mean_recall': 'Mean Recall', 'mean_precision': 'Mean Precision',
                 'mean_accuracy': 'Mean Accuracy'}


# --------------------------------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------------------------------
def load_history(run_id):
    with open(EXP / 'history' / (run_id + '.json')) as ifs:
        return json.load(ifs)


def epoch_curves(run_id):
    """Per-epoch curves of a run as {'epoch', 'train_loss', 'val_loss', 'val_map50', 'map_source'} (lists).

    YOLO (results.csv): loss = box + cls + dfl, val mAP50 = Ultralytics' (COCO 101-point, clipped GT).
    torchvision (history.csv): loss = classification + bbox regression, val mAP50 = challenge metric (every
    `eval_every` epochs; NaN elsewhere)."""
    run_dir = EXP / 'runs' / run_id
    if (run_dir / 'results.csv').exists():
        with open(run_dir / 'results.csv') as ifs:
            rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(ifs)]
        tl = [r['train/box_loss'] + r['train/cls_loss'] + r['train/dfl_loss'] for r in rows]
        vl = [r['val/box_loss'] + r['val/cls_loss'] + r['val/dfl_loss'] for r in rows]
        return {'epoch': [int(r['epoch']) for r in rows], 'train_loss': tl, 'val_loss': vl,
                'val_map50': [r['metrics/mAP50(B)'] for r in rows], 'map_source': 'Ultralytics mAP50',
                'parts': {'box': ([r['train/box_loss'] for r in rows], [r['val/box_loss'] for r in rows]),
                          'cls': ([r['train/cls_loss'] for r in rows], [r['val/cls_loss'] for r in rows]),
                          'dfl': ([r['train/dfl_loss'] for r in rows], [r['val/dfl_loss'] for r in rows])}}
    with open(run_dir / 'history.csv') as ifs:
        rows = list(csv.DictReader(ifs))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, '') else np.nan   # noqa: E731
    return {'epoch': [int(r['epoch']) for r in rows], 'train_loss': [f(r, 'train_loss') for r in rows],
            'val_loss': [f(r, 'val_loss') for r in rows], 'val_map50': [f(r, 'val_mAP50') for r in rows],
            'map_source': 'VOC mAP@50',
            'parts': {'cls': ([f(r, 'train_classification') for r in rows], [f(r, 'val_classification') for r in rows]),
                      'box': ([f(r, 'train_bbox_regression') for r in rows], [f(r, 'val_bbox_regression') for r in rows])}}


_RECORDS = {}

INFER_KEYS = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CLASS_NAMES]


def run_rows():
    """experiments.csv rows by id, plus one pseudo-row per inference variant (CHG-017): every
    experiments/infer/<stem>_val.json written by predict.py --split val (NMS / TTA variants of a run) or
    tools/ensemble.py. A variant keeps the training fields of its base run and replaces the val metrics; its
    `variant` field says what changed ('NMS 0,5 + TTA'); an ensemble has model 'ensemble' and no training fields."""
    with open(EXP / 'experiments.csv', newline='') as ifs:
        rows = {r['id']: dict(r, variant='') for r in csv.DictReader(ifs)}
    for p in sorted((EXP / 'infer').glob('*_val.json')):
        stem = p.name[:-len('_val.json')]
        j = json.loads(p.read_text())
        if 'run_id' in j and j['run_id'] in rows:
            r = dict(rows[j['run_id']])
            inf = j.get('infer', {})
            parts = []
            if inf.get('iou') is not None:
                parts.append('NMS %s' % str(inf['iou']).replace('.', ','))
            if inf.get('augment'):
                parts.append('TTA')
            r['variant'] = ' + '.join(parts)
        elif 'ensemble' in j:
            r = {k: '' for k in next(iter(rows.values()))}
            r.update(model='ensemble', exp_id='IDEA-004', pretrained='True', config=json.dumps({'family': 'ensemble'}),
                     variant=' + '.join(j['ensemble']['stems']))
        else:
            continue
        r['id'] = stem
        r.update({k: str(j[k]) for k in INFER_KEYS if k in j})
        rows[stem] = r
    return rows


def input_size(cfg):
    """Real network input side: YOLO imgsz; torchvision resizes inside the model (SSD300: 300, SSDlite: 320,
    RetinaNet and Faster R-CNN: min side 800) unless tv_args.min_size overrides it."""
    if cfg['family'] == 'ensemble':
        return '--'
    if cfg['family'] == 'yolo':
        return cfg['imgsz']
    if cfg.get('tv_args', {}).get('min_size'):
        return cfg['tv_args']['min_size']
    return {'ssd300_vgg16': 300, 'ssdlite320': 320, 'retinanet_r50_fpn_v2': 800,
            'fasterrcnn_r50_fpn_v2': 800, 'fasterrcnn_mbv3_fpn': 800}[cfg['model']]


def val_records(run_id, gt=None):
    """det_metrics.Records of the saved val detections of a run (no GPU). Cached: matching is the slow part."""
    if run_id in _RECORDS:
        return _RECORDS[run_id]
    import det_metrics
    from xview_det import load_annotations, load_dets
    gt = gt if gt is not None else load_annotations()
    dets, files = load_dets(EXP / 'preds' / (run_id + '_val.npz'))
    _RECORDS[run_id] = det_metrics.match(dets, gt, files)
    return _RECORDS[run_id]


# --------------------------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------------------------
def _ax(ax, figsize=(6.4, 3.8)):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_losses(run_id, ax=None, label=None, color=PALETTE[0]):
    """Train (dashed) and validation (solid) total loss per epoch."""
    ax = _ax(ax)
    c = epoch_curves(run_id)
    mk = 'o' if len(c['epoch']) < 15 else None
    ax.plot(c['epoch'], c['train_loss'], '--', marker=mk, ms=3, color=color, label='%s train' % (label or run_id))
    ax.plot(c['epoch'], c['val_loss'], '-', marker=mk, ms=3, color=color, label='%s val' % (label or run_id))
    ax.set_xlabel('epoch'); ax.set_ylabel('loss'); ax.legend(fontsize=7)
    return ax


def plot_map_curve(run_id, ax=None, label=None, color=PALETTE[0]):
    ax = _ax(ax)
    c = epoch_curves(run_id)
    e, m = np.array(c['epoch']), np.array(c['val_map50'], float)
    ok = ~np.isnan(m)
    ax.plot(e[ok], m[ok], '-o', ms=3, color=color, label='%s (%s)' % (label or run_id, c['map_source']))
    ax.set_xlabel('epoch'); ax.set_ylabel('val mAP@50'); ax.legend(fontsize=7)
    return ax


def plot_pr_curves(rec, ax=None, title=None):
    """Per-class precision-recall curves of the challenge metric (as the professor's draw_precision_recall)."""
    import det_metrics
    ax = _ax(ax, (5.0, 4.2))
    for c, name in enumerate(CLASS_NAMES):
        r, p, _ = det_metrics.pr_curve(rec, c)
        ap = det_metrics.calc_ap(r, p)
        ax.plot(r, p, color=CLASS_COLORS[name], label='%s [AP %.3f]' % (name, ap))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.legend(loc='upper right', fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_confusion(cm, ax=None, normalize=True, title=None):
    """Detection confusion matrix [BACKGROUND, classes] x [BACKGROUND, classes] (rows = annotation), as cell 20."""
    import matplotlib.pyplot as plt
    ax = _ax(ax, (5.2, 4.4))
    cm = np.array(cm, float)
    names = ['BACKGROUND'] + CLASS_NAMES
    shown = cm / np.maximum(cm.sum(1, keepdims=True), np.finfo(float).eps) if normalize else cm
    im = ax.imshow(shown, cmap='Blues', vmin=0, vmax=1 if normalize else None)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
           xlabel='Prediction', ylabel='Annotation')
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] == 0 and i == j == 0:
                continue
            txt = ('%.2f\n(%d)' % (shown[i, j], cm[i, j])) if normalize else '%d' % cm[i, j]
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.5,
                    color='white' if shown[i, j] > 0.5 * np.nanmax(shown) else INK2)
    if title:
        ax.set_title(title)
    return ax


def plot_metric_bars(rows, labels, ax=None, keys=('mAP50', 'mean_recall', 'mean_precision', 'mean_accuracy')):
    """Grouped bars: one group per metric, one bar per model. rows: list of dicts with the metric keys."""
    ax = _ax(ax)
    n = len(rows)
    w = 0.8 / max(n, 1)
    x = np.arange(len(keys))
    for i, (r, lab) in enumerate(zip(rows, labels)):
        vals = [float(r[k]) for k in keys]
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, color=PALETTE[i % len(PALETTE)], label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, '%.2f' % v, ha='center', va='bottom', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([METRIC_LABELS[k] for k in keys]); ax.set_ylabel('validation')
    ax.legend(fontsize=7)
    return ax


def plot_class_ap(rows, labels, ax=None):
    ax = _ax(ax)
    n = len(rows)
    w = 0.8 / max(n, 1)
    x = np.arange(len(CLASS_NAMES))
    for i, (r, lab) in enumerate(zip(rows, labels)):
        vals = [float(r['AP_' + c]) for c in CLASS_NAMES]
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w, color=PALETTE[i % len(PALETTE)], label=lab)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES); ax.set_ylabel('validation AP@50')
    if n > 4:   # many models: legend in a band above the bars (two rows), no AP ticks above 1 under it
        top = ax.get_ylim()[1]
        ax.set_ylim(top=top * 1.35)
        ax.set_yticks([t for t in ax.get_yticks() if t <= min(1.0, top) + 1e-9])
        ax.legend(fontsize=7, ncol=4, loc='upper center')
    else:
        ax.legend(fontsize=7)
    return ax


def plot_conf_sweep(rows, ax=None, max_det=None):
    """Challenge metrics vs export confidence threshold (tools/infer_sweep.py output rows)."""
    ax = _ax(ax)
    md = max_det or max(int(r['max_det']) for r in rows)
    sel = sorted([r for r in rows if int(r['max_det']) == md], key=lambda r: float(r['conf']))
    for k, col in zip(METRIC_LABELS, PALETTE):
        ax.plot([float(r['conf']) for r in sel], [float(r[k]) for r in sel], '-o', ms=3, color=col, label=METRIC_LABELS[k])
    ax.set_xscale('log'); ax.set_xlabel('export confidence threshold (log)'); ax.set_ylabel('validation')
    ax.legend(fontsize=7)
    return ax


def plot_detections(filename, dets=None, gt=None, conf=0.25, ax=None, title=None):
    """Tile with ground truth (thin, grey) and detections above `conf` (class colour), like the course figure 2."""
    from matplotlib.patches import Rectangle
    from xview_det import load_geoimage
    ax = _ax(ax, (5, 5))
    ax.imshow(load_geoimage(filename))
    ax.set_axis_off()
    if gt is not None:
        for (x1, y1, x2, y2), c in zip(gt['boxes'], gt['labels']):
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=0.6, ec='white', alpha=0.8))
    if dets is not None:
        b, s, l = dets
        for (x1, y1, x2, y2), sc, c in zip(b, s, l):
            if sc >= conf:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=0.9, ec=CLASS_COLORS[CLASS_NAMES[int(c)]]))
    ax.set_xlim(0, 640); ax.set_ylim(640, 0)
    if title:
        ax.set_title(title, fontsize=8)
    return ax


def plot_dataset(gt, files, axes=None):
    """Boxes per class (log) and box-size distribution (sqrt of area, raw GT clipped to the tile) for `files`."""
    import matplotlib.pyplot as plt
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    counts = np.zeros(len(CLASS_NAMES), int)
    sizes = {c: [] for c in range(len(CLASS_NAMES))}
    for f in files:
        b, l = gt[f]['boxes'], gt[f]['labels']
        counts += np.bincount(l, minlength=len(CLASS_NAMES))
        bc = b.copy(); bc[:, [0, 2]] = bc[:, [0, 2]].clip(0, 640); bc[:, [1, 3]] = bc[:, [1, 3]].clip(0, 640)
        s = np.sqrt(np.maximum(bc[:, 2] - bc[:, 0], 0) * np.maximum(bc[:, 3] - bc[:, 1], 0))
        for c in range(len(CLASS_NAMES)):
            sizes[c].extend(s[l == c].tolist())
    axes[0].bar(CLASS_NAMES, counts, color=[CLASS_COLORS[c] for c in CLASS_NAMES])
    axes[0].set_yscale('log'); axes[0].set_ylabel('boxes (log)')
    for i, v in enumerate(counts):
        axes[0].text(i, v, '{:,}'.format(v), ha='center', va='bottom', fontsize=7)
    bins = np.logspace(0, np.log10(700), 40)
    for c, name in enumerate(CLASS_NAMES):
        axes[1].hist(sizes[c], bins=bins, histtype='step', color=CLASS_COLORS[name], label=name, lw=1.4)
    axes[1].set_xscale('log'); axes[1].set_xlabel('box size: sqrt(area) in px (log)'); axes[1].set_ylabel('boxes')
    axes[1].axvline(32, color=GREY, ls=':', lw=1); axes[1].legend(fontsize=7)
    return axes, counts, sizes
