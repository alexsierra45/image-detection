"""Challenge submission from a finished run (CHG-004): test detections -> submissions/<EXP>/prediction.{json,zip}.

    python predict.py <run_id> [--conf 0.001] [--max-det 1500] [--iou 0.7] [--augment] [--tag <name>]
    python predict.py <run_id> --split val --iou 0.5 --tag nms05     # inference variant on val (CHG-013)

Reads the run config from experiments/history/<run_id>.json, predicts the 852 test tiles, writes the JSON in
the professor's format (xview_det.to_submission), zips it and checks the schema. Needs a GPU (SLURM job).
"""
import argparse
import json
import zipfile

from train_det import HIST_DIR, PREDS_DIR, ROOT, predict_yolo
from xview_det import save_dets, test_filenames, to_submission


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_id')
    p.add_argument('--conf', type=float)
    p.add_argument('--max-det', type=int)
    p.add_argument('--iou', type=float)
    p.add_argument('--augment', action='store_true')
    p.add_argument('--tag', default='')
    p.add_argument('--split', choices=['test', 'val'], default='test')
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
    else:
        files = test_filenames()
        assert len(files) == 852, len(files)
    if cfg['family'] == 'yolo':
        dets = predict_yolo(weights, files, infer, cfg['imgsz'])
    else:
        import tv_detectors
        dets = tv_detectors.predict(weights, dict(cfg, infer=infer), files)
    save_dets(PREDS_DIR / ('%s%s_%s.npz' % (a.run_id, a.tag and '_' + a.tag, a.split)), dets, files)
    if a.split == 'val':     # metrics of the inference variant, same evaluator as the runs
        import det_metrics
        from train_det import EXP_DIR
        from xview_det import CATEGORIES, load_annotations
        m = det_metrics.evaluate(dets, load_annotations(), files)
        keys = ['mAP50', 'mean_accuracy', 'mean_precision', 'mean_recall', 'n_det'] + ['AP_' + c for c in CATEGORIES.values()]
        out = EXP_DIR / 'infer'
        out.mkdir(exist_ok=True)
        with open(out / ('%s_%s_val.json' % (a.run_id, a.tag)), 'w') as ofs:
            json.dump({'run_id': a.run_id, 'infer': infer, **{k: m[k] for k in keys}}, ofs, indent=1, default=float)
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
