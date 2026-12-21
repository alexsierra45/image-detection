"""Challenge submission from a finished run (CHG-004): test detections -> submissions/<EXP>/prediction.{json,zip}.

    python predict.py <run_id> [--conf 0.001] [--max-det 1500] [--iou 0.7] [--augment] [--tag <name>]
    python predict.py <run_id> --split val --iou 0.5 --tag nms05     # inference variant on val (CHG-013)
    python predict.py <run_id> --split val --iou 0.5 --augment --save-views --tag nms05_tta   # + per-view npz (CHG-018)
    python predict.py <run_id> --split train --conf 0.1        # train tiles, for tools/hard_negatives.py (CHG-025)

Reads the run config from experiments/history/<run_id>.json, predicts the 852 test tiles, writes the JSON in
the professor's format (xview_det.to_submission), zips it and checks the schema. Needs a GPU (SLURM job).
"""
import argparse
import json
import time
import zipfile

import numpy as np

from train_det import HIST_DIR, PREDS_DIR, ROOT, predict_yolo
from xview_det import save_dets, test_filenames, to_submission


def save_view_dets(path, views, filenames):
    """Like xview_det.save_dets plus a 'view' array (index into fusion.VIEWS) per detection."""
    idx = {f: i for i, f in enumerate(filenames)}
    rows = [(idx[f],) + v for f, v in views.items() if len(v[0])]
    cat = lambda k, dt, empty: np.concatenate([r[k] for r in rows]).astype(dt) if rows else empty   # noqa: E731
    np.savez_compressed(path, filenames=np.array(filenames),
                        image=np.concatenate([np.full(len(r[1]), r[0], np.int32) for r in rows]) if rows else np.zeros(0, np.int32),
                        boxes=cat(1, np.float32, np.zeros((0, 4), np.float32)), scores=cat(2, np.float32, np.zeros(0, np.float32)),
                        labels=cat(3, np.int8, np.zeros(0, np.int8)), view=cat(4, np.int8, np.zeros(0, np.int8)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_id')
    p.add_argument('--conf', type=float)
    p.add_argument('--max-det', type=int)
    p.add_argument('--iou', type=float)
    p.add_argument('--augment', action='store_true')
    p.add_argument('--tag', default='')
    p.add_argument('--split', choices=['test', 'val', 'train'], default='test')   # train: hard-negative mining (CHG-025)
    p.add_argument('--save-views', action='store_true', help='TTA de torchvision: guarda también las detecciones de cada vista antes de fusionar')
    a = p.parse_args()
    with open(HIST_DIR / (a.run_id + '.json')) as ifs:
        h = json.load(ifs)
    cfg, weights = h['config'], h['weights']
    infer = dict(cfg['infer'])
    for k, v in [('conf', a.conf), ('max_det', a.max_det), ('iou', a.iou)]:
        if v is not None:
            infer[k] = v
    if a.augment:
        infer['augment'] = True
    if a.split == 'val':
        assert a.tag, '--split val necesita --tag (no se pisa experiments/preds/<run>_val.npz)'
        from xview_det import get_split
        files = get_split()['val']
    elif a.split == 'train':
        from xview_det import get_split
        files = get_split()['train']
    else:
        files = test_filenames()
        assert len(files) == 852, len(files)
    views = {} if a.save_views else None
    assert not a.save_views or (a.augment and cfg['family'] != 'yolo'), '--save-views solo con --augment en modelos torchvision'
    t0 = time.time()
    if cfg['family'] == 'yolo':
        dets = predict_yolo(weights, files, infer, cfg['imgsz'])
    else:
        import tv_detectors
        dets = tv_detectors.predict(weights, dict(cfg, infer=infer), files, views_out=views)
    ms_tile = 1000 * (time.time() - t0) / len(files)    # includes model load and data loading
    gpu = __import__('torch').cuda.get_device_name(0)
    print('TIME %.1f ms/tile on %s (%d tiles, incl. model load)' % (ms_tile, gpu, len(files)))
    if views is not None:
        save_view_dets(PREDS_DIR / ('%s%s_views_%s.npz' % (a.run_id, a.tag and '_' + a.tag, a.split)), views, files)
    save_dets(PREDS_DIR / ('%s%s_%s.npz' % (a.run_id, a.tag and '_' + a.tag, a.split)), dets, files)
    if a.split == 'train':   # only the npz (hard-negative mining); never a submission (ISS-009)
        return
    if a.split == 'val':     # metrics of the inference variant, same evaluator as the runs
        import det_metrics
        from train_det import EXP_DIR
        from xview_det import CATEGORIES, load_annotations
        m = det_metrics.evaluate(dets, load_annotations(), files)
        keys = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CATEGORIES.values()]
        out = EXP_DIR / 'infer'
        out.mkdir(exist_ok=True)
        with open(out / ('%s_%s_val.json' % (a.run_id, a.tag)), 'w') as ofs:
            json.dump({'run_id': a.run_id, 'infer': infer, 'ms_per_tile': ms_tile, 'gpu': gpu, **{k: m[k] for k in keys}},
                      ofs, indent=1, default=float)
        print('VAL %s [%s] %s: %s' % (a.run_id, a.tag, infer, {k: round(float(m[k]), 4) for k in keys}))
        return
    sub = to_submission(dets, files)
    out = ROOT / 'submissions' / (h['row']['exp_id'] + (a.tag and '_' + a.tag))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'prediction.json', 'w') as ofs:
        json.dump(sub, ofs)
    with zipfile.ZipFile(out / 'prediction.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'prediction.json', 'prediction.json')
    with open(out / 'submission_info.json', 'w') as ofs:
        json.dump({'run_id': a.run_id, 'weights': weights, 'infer': infer, 'n_images': len(sub['images']),
                   'n_detections': len(sub['annotations'])}, ofs, indent=1)
    # schema check against the professor's notebook (cell 23)
    assert set(sub) == {'images', 'annotations', 'categories'}
    img0 = next(iter(sub['images'].values()))
    assert set(img0) == {'image_id', 'filename', 'num_objects', 'width', 'height'} and img0['filename'].startswith('xview_test/')
    if sub['annotations']:
        a0 = next(iter(sub['annotations'].values()))
        assert set(a0) == {'image_id', 'category_id', 'bbox', 'confidence'} and isinstance(a0['confidence'], str)
    print('OK %s: %d imágenes, %d detecciones -> %s' % (a.run_id, len(sub['images']), len(sub['annotations']), out / 'prediction.zip'))


if __name__ == '__main__':
    main()
