"""EXP-025 (IDEA-008): hard-negative oversampling for YOLO. CPU only, from saved train predictions (CHG-025).

    python predict.py EXP-030_yolo11m_1024 --split train --conf 0.1      # GPU, ~5 min
    python tools/hard_negatives.py [--base EXP-030_yolo11m_1024] [--classes Truck Building] [--conf 0.25]
                                   [--top-frac 0.15] [--copies 1]

1) Background FP: a detection of one of --classes with score >= --conf whose IoU with EVERY ground-truth box (any
   class) is < 0.1 (TIDE's background error, t_b = 0.1 [R14]; IoU with the evaluator's +1 px convention).
2) Tile score = sum of the scores of its background FPs. The --top-frac of train tiles with the highest score
   (score > 0) get --copies extra copies in the training list.
3) Writes cache/yolo/images/train_hn/ (symlinks: all train tiles + copies named <stem>__hnK.tif),
   cache/yolo/labels/train_hn/ (symlinks to the train labels) and cache/yolo/xview_det_hn.yaml (val unchanged).
   The original train/ dirs and their label cache are not touched.
4) experiments/hard_negatives/<base>.json: selection, counts per class, and the same background-FP rate on val (from
   experiments/preds/<base>_val.npz) to judge how much the train predictions are biased by memorisation.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from det_metrics import _iou_matrix  # noqa: E402
from xview_det import CATEGORIES, NAME2ID, YOLO_DIR, get_split, load_annotations, load_dets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PREDS = ROOT / 'experiments' / 'preds'
OUT = ROOT / 'experiments' / 'hard_negatives'


def background_fp(dets, anns, files, classes, conf):
    """{file: (n_bg_fp per class (dict), score sum)} for the given files."""
    out = {}
    for f in files:
        b, s, l = dets.get(f, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)))
        keep = (s >= conf) & np.isin(l, classes)
        b, s, l = b[keep], s[keep], l[keep]
        gt = anns[f]['boxes']
        if len(b) and len(gt):
            bg = _iou_matrix(b, gt).max(1) < 0.1
        else:
            bg = np.ones(len(b), bool)
        out[f] = ({CATEGORIES[c]: int((bg & (l == c)).sum()) for c in classes}, float(s[bg].sum()))
    return out


def summarise(fp, files):
    n = len(files)
    per = {c: sum(fp[f][0][c] for f in files) for c in next(iter(fp.values()))[0]}
    return {'tiles': n, 'bg_fp': per, 'bg_fp_per_tile': {c: v / n for c, v in per.items()},
            'tiles_with_fp': sum(fp[f][1] > 0 for f in files)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='EXP-030_yolo11m_1024')
    p.add_argument('--classes', nargs='+', default=['Truck', 'Building'])
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--top-frac', type=float, default=0.15)
    p.add_argument('--copies', type=int, default=1)
    a = p.parse_args()
    classes = [NAME2ID[c] for c in a.classes]
    anns, split = load_annotations(), get_split()
    train, val = split['train'], split['val']

    dets_tr, _ = load_dets(PREDS / ('%s_train.npz' % a.base))
    fp_tr = background_fp(dets_tr, anns, train, classes, a.conf)
    report = {'base': a.base, 'classes': a.classes, 'conf': a.conf, 'top_frac': a.top_frac, 'copies': a.copies,
              'train': summarise(fp_tr, train)}
    val_npz = PREDS / ('%s_val.npz' % a.base)
    if val_npz.exists():
        dets_va, _ = load_dets(val_npz)
        report['val'] = summarise(background_fp(dets_va, anns, val, classes, a.conf), val)

    ranked = sorted((f for f in train if fp_tr[f][1] > 0), key=lambda f: -fp_tr[f][1])
    sel = ranked[:int(round(a.top_frac * len(train)))]
    sel_fp = summarise(fp_tr, sel) if sel else {}
    report.update({'selected': len(sel), 'selected_share_of_bg_fp': {
        c: sel_fp['bg_fp'][c] / max(report['train']['bg_fp'][c], 1) for c in a.classes} if sel else {},
        'min_score_selected': fp_tr[sel[-1]][1] if sel else None,
        'selected_gt_per_class': {CATEGORIES[c]: int(sum((anns[f]['labels'] == c).sum() for f in sel))
                                  for c in CATEGORIES},
        'train_gt_per_class': {CATEGORIES[c]: int(sum((anns[f]['labels'] == c).sum() for f in train))
                               for c in CATEGORIES},
        'files': sel})

    img_dir, lab_dir = YOLO_DIR / 'images' / 'train_hn', YOLO_DIR / 'labels' / 'train_hn'
    for d in (img_dir, lab_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():              # rebuilt from scratch: the selection may change
            old.unlink()
    n_img = 0
    copies = {f: a.copies for f in sel}
    for f in train:
        stem = os.path.splitext(os.path.basename(f))[0]
        src_img = (YOLO_DIR / 'images' / 'train' / (stem + '.tif')).resolve()
        src_lab = (YOLO_DIR / 'labels' / 'train' / (stem + '.txt')).resolve()
        for k in range(1 + copies.get(f, 0)):
            name = stem if k == 0 else '%s__hn%d' % (stem, k)
            (img_dir / (name + '.tif')).symlink_to(src_img)
            (lab_dir / (name + '.txt')).symlink_to(src_lab)
            n_img += 1
    names = '\n'.join('  %d: %s' % (k, v) for k, v in CATEGORIES.items())
    with open(YOLO_DIR / 'xview_det_hn.yaml', 'w') as ofs:
        ofs.write('path: %s\ntrain: images/train_hn\nval: images/val\ntest: images/test\nnames:\n%s\n'
                  % (YOLO_DIR.resolve(), names))
    report['train_hn_images'] = n_img
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ('%s.json' % a.base), 'w') as ofs:
        json.dump(report, ofs, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=1))


if __name__ == '__main__':
    main()
