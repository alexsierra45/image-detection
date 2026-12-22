"""EXP-028 §5.5: independent checks of a prediction.zip before uploading it (CHG-028). CPU only, seconds.

    python tools/check_submission.py submissions/<tag>/prediction.zip

Checks against the professor's format (detector_example.ipynb, cell 23) and the test set:
- one prediction.json at the zip root with exactly the keys images / annotations / categories;
- images: the 852 test tiles, each once, filenames 'xview_test/...', the same ids and sizes as the tifs;
- annotations: image_id known, category_id one of the 4 class names, bbox 4 finite numbers with x1 < x2, y1 < y2
  inside the tile (a margin of 1 px), confidence a string that parses to a finite float in [0, 1];
- at most 1500 detections per image; reports detections per image and per class and the minimum confidence.
Exit code 1 on any failure.
"""
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xview_det import CATEGORIES, test_filenames  # noqa: E402


def main(path):
    errors = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if names != ['prediction.json']:
            errors.append('el zip debe contener solo prediction.json en la raíz: %s' % names)
        sub = json.loads(z.read('prediction.json'))
    if set(sub) != {'images', 'annotations', 'categories'}:
        errors.append('claves de primer nivel: %s' % sorted(sub))
    imgs = sub['images']
    fns = [v['filename'] for v in imgs.values()]
    test = test_filenames()
    if len(imgs) != 852 or sorted(fns) != sorted(test) or len(set(fns)) != len(fns):
        errors.append('imágenes: %d (únicas %d), esperadas las 852 de test' % (len(fns), len(set(fns))))
    sizes = {}
    for k, v in imgs.items():
        if set(v) != {'image_id', 'filename', 'num_objects', 'width', 'height'}:
            errors.append('campos de imagen %s: %s' % (k, sorted(v))); break
        sizes[v['image_id']] = (v['width'], v['height'])
    valid = set(CATEGORIES.values())
    per_img, per_cls, bad, min_conf = Counter(), Counter(), Counter(), 1.0
    for a in sub['annotations'].values():
        if set(a) != {'image_id', 'category_id', 'bbox', 'confidence'}:
            bad['campos'] += 1; continue
        if a['image_id'] not in sizes:
            bad['image_id'] += 1; continue
        if a['category_id'] not in valid:
            bad['clase'] += 1
        b = a['bbox']
        w, h = sizes[a['image_id']]
        if (len(b) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in b)
                or not (b[0] < b[2] and b[1] < b[3]) or b[0] < -1 or b[1] < -1 or b[2] > w + 1 or b[3] > h + 1):
            bad['bbox'] += 1
        try:
            c = float(a['confidence'])
            if not isinstance(a['confidence'], str) or not math.isfinite(c) or not 0 <= c <= 1:
                bad['confianza'] += 1
            min_conf = min(min_conf, c)
        except ValueError:
            bad['confianza'] += 1
        per_img[a['image_id']] += 1
        per_cls[a['category_id']] += 1
    if bad:
        errors.append('anotaciones inválidas: %s' % dict(bad))
    if per_img and max(per_img.values()) > 1500:
        errors.append('más de 1500 detecciones en una imagen: %d' % max(per_img.values()))
    n = len(sub['annotations'])
    print('%s: %d imágenes, %d detecciones (%.0f/imagen, máx %d), conf mínima %.4f, por clase %s' % (
        path, len(imgs), n, n / max(len(imgs), 1), max(per_img.values()) if per_img else 0, min_conf, dict(per_cls)))
    for e in errors:
        print('ERROR', e)
    print('OK' if not errors else 'FALLA')
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
