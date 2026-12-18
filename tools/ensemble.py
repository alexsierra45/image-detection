"""IDEA-004 / CHG-016: ensemble of saved detections of several runs with fusion.fuse (WBF-like box voting). CPU only.

    python tools/ensemble.py --tag ens_y_f EXP-002_yolo11s_nms05 EXP-010_frcnn_anch16_nms05 [--weights 1 1] [--iou 0.5]
    python tools/ensemble.py --split test --tag ... <stems with _test.npz>     -> submissions/<tag>/prediction.zip

Inputs are experiments/preds/<stem>_<split>.npz (same filenames, same order). Val: writes preds/<tag>_val.npz
(usable by tools/compare.py and tools/class_thresholds.py as run id <tag>) and experiments/infer/<tag>_val.json.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion import fuse  # noqa: E402
from train_det import EXP_DIR, PREDS_DIR, ROOT  # noqa: E402
from xview_det import CATEGORIES, load_annotations, load_dets, save_dets, to_submission  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stems', nargs='+')
    p.add_argument('--tag', required=True)
    p.add_argument('--weights', type=float, nargs='*')
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--conf', type=float, default=0.001)
    p.add_argument('--max-det', type=int, default=1500)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    a = p.parse_args()
    weights = a.weights or [1.0] * len(a.stems)
    assert len(weights) == len(a.stems)
    srcs = [load_dets(PREDS_DIR / ('%s_%s.npz' % (s, a.split))) for s in a.stems]
    files = srcs[0][1]
    assert all(f == files for _, f in srcs), 'los npz no cubren las mismas imágenes'
    torch.set_num_threads(2)
    dets = {}
    for f in files:
        bl, sl, ll = [], [], []
        for d, _ in srcs:
            b, s, l = d[f]
            bl.append(torch.from_numpy(b)); sl.append(torch.from_numpy(s)); ll.append(torch.from_numpy(l))
        b, s, l = fuse(bl, sl, ll, weights, a.iou, a.max_det, a.conf)
        dets[f] = (b.numpy().astype(np.float64), s.numpy().astype(np.float64), l.numpy().astype(np.int64))
    save_dets(PREDS_DIR / ('%s_%s.npz' % (a.tag, a.split)), dets, files)
    info = {'stems': a.stems, 'weights': weights, 'iou': a.iou, 'conf': a.conf, 'max_det': a.max_det}
    if a.split == 'val':
        import det_metrics
        m = det_metrics.evaluate(dets, load_annotations(), files)
        keys = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CATEGORIES.values()]
        out = EXP_DIR / 'infer'
        out.mkdir(exist_ok=True)
        with open(out / ('%s_val.json' % a.tag), 'w') as ofs:
            json.dump({'ensemble': info, **{k: m[k] for k in keys}}, ofs, indent=1, default=float)
        print('VAL %s %s: %s' % (a.tag, info, {k: round(float(m[k]), 4) for k in keys}))
        return
    sub = to_submission(dets, files)
    out = ROOT / 'submissions' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'prediction.json', 'w') as ofs:
        json.dump(sub, ofs)
    with zipfile.ZipFile(out / 'prediction.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'prediction.json', 'prediction.json')
    with open(out / 'submission_info.json', 'w') as ofs:
        json.dump({**info, 'n_images': len(sub['images']), 'n_detections': len(sub['annotations'])}, ofs, indent=1)
    print('OK %s: %d imágenes, %d detecciones -> %s' % (a.tag, len(sub['images']), len(sub['annotations']), out / 'prediction.zip'))


if __name__ == '__main__':
    main()
