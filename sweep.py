"""Experiment definitions, one SLURM job per name (DEC-003): `python sweep.py <name> [<name> ...]`.

Each name maps to (run_id, exp_id, phase, change, cfg). One factor changes with respect to the stated base.
Runs already in experiments/experiments.csv are skipped, so a job can be resubmitted after a failure.
"""
import os
import sys

os.environ.setdefault('YOLO_OFFLINE', '1')
from train_det import DEFAULT_CFG, merge_cfg, run  # noqa: E402

# EXP-001: yolo11n COCO, 640, flips, max_det 1500, conf 0.001.
# ISS-006/CHG-010: Ultralytics `time` (hours) REPLACES `epochs` (re-estimated after epoch 1) and EarlyStopping
# (patience 100) stops it; every YOLO run shares the same 2.1 h budget so EXP-001/002 differ only in size.
BASE = merge_cfg(DEFAULT_CFG, yolo_args={'time': 2.1})

# Delivery 2 base (EXP-009): Faster R-CNN with the schedule of EXP-007 (18 epochs, batch 8, SGD 0.01, guard 1.9 h)
FRCNN = merge_cfg(BASE, family='tv', model='fasterrcnn_r50_fpn_v2', epochs=18, batch=8,
                  tv_args={'lr': 0.01, 'max_hours': 1.9})
# Base of P9: EXP-010 (anchors 16-256) with the second-stage NMS 0.5 adopted in EXP-013
FRCNN2 = merge_cfg(FRCNN, infer={'iou': 0.5}, tv_args={'anchor_sizes': [16, 32, 64, 128, 256]})

RUNS = {
    # end-to-end check of the pipeline on 5 % of the data (debug-gpu, 20 min)
    'smoke': ('SMOKE_yolo11n', 'SMOKE', 'P0', 'smoke test (5 % train, 2 épocas)',
              merge_cfg(BASE, epochs=2, fraction=0.05, yolo_args={'cache': False, 'workers': 4, 'time': None})),
    'smoke_tv': ('SMOKE_retinanet', 'SMOKE', 'P0', 'smoke test torchvision (5 % train, 1 época)',
                 merge_cfg(BASE, family='tv', model='retinanet_r50_fpn_v2', epochs=1, fraction=0.05, batch=4,
                           tv_args={'workers': 4, 'eval_every': 1})),
    # P1: YOLO, model size (base: EXP-001)
    'exp001': ('EXP-001_yolo11n', 'EXP-001', 'P1', 'YOLO11n COCO, 640, presupuesto 2,1 h (baseline)', BASE),
    'exp002': ('EXP-002_yolo11s', 'EXP-002', 'P1', 'talla s', merge_cfg(BASE, model='yolo11s')),   # ran with time 2.1
    'exp003': ('EXP-003_yolo11m', 'EXP-003', 'P1', 'talla m', merge_cfg(BASE, model='yolo11m')),
    # P2: pretrained COCO vs from scratch (base: EXP-001, the cheapest size)
    'exp004': ('EXP-004_yolo11n_scratch', 'EXP-004', 'P2', 'desde cero (sin COCO)', merge_cfg(BASE, pretrained=False)),
    # P4: classic single-stage detectors from torchvision (COCO), same split and metric
    'exp006': ('EXP-006_ssd300', 'EXP-006', 'P4', 'SSD300-VGG16 COCO, entrada 300 (original)',
               merge_cfg(BASE, family='tv', model='ssd300_vgg16', epochs=24, batch=32,
                         tv_args={'lr': 0.01, 'max_hours': 1.4})),   # CHG-009
    'exp007': ('EXP-007_retinanet', 'EXP-007', 'P4', 'RetinaNet-R50-FPN v2 COCO, entrada 800 (original)',
               merge_cfg(BASE, family='tv', model='retinanet_r50_fpn_v2', epochs=18, batch=8,   # CHG-009: 24 -> 18 ép.
                         tv_args={'lr': 0.01, 'max_hours': 1.9})),
    # ---- delivery 2 (DEC-007): two-stage Faster R-CNN, same split / metric / inference (CHG-013) ----
    'smoke_frcnn': ('SMOKE_frcnn', 'SMOKE', 'P0', 'smoke test Faster R-CNN (5 % train, 1 época)',
                    merge_cfg(FRCNN, epochs=1, fraction=0.05, tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None})),
    'smoke_frcnn1024': ('SMOKE_frcnn1024', 'SMOKE', 'P0', 'smoke test Faster R-CNN entrada 1024 (memoria)',
                        merge_cfg(FRCNN, epochs=1, fraction=0.05, tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None,
                                                                         'min_size': 1024})),
    # P6: one stage vs two stages, same backbone family, input, schedule and inference as EXP-007 (RetinaNet)
    'exp009': ('EXP-009_frcnn', 'EXP-009', 'P6', 'Faster R-CNN R50-FPN v2 COCO, entrada 800 (dos etapas)', FRCNN),
    # P7: single factors on EXP-009
    'exp010': ('EXP-010_frcnn_anch16', 'EXP-010', 'P7', 'anclas RPN 16-256 (en vez de 32-512)',
               merge_cfg(FRCNN, tv_args={'anchor_sizes': [16, 32, 64, 128, 256]})),
    'exp011': ('EXP-011_frcnn_1024', 'EXP-011', 'P7', 'entrada 1024 (en vez de 800)',
               merge_cfg(FRCNN, tv_args={'min_size': 1024})),
    'exp012': ('EXP-012_frcnn_mbv3', 'EXP-012', 'P7', 'backbone MobileNetV3-Large-FPN (en vez de ResNet50-FPN)',
               merge_cfg(FRCNN, model='fasterrcnn_mbv3_fpn')),
    # P9 (next-ideas 2026-12-16): one factor each over EXP-010, evaluated with NMS 0.5 (EXP-013), so the base for
    # the comparison is EXP-010_frcnn_anch16_nms05 (same weights selection rule, val mAP@50)
    'smoke_frcnn2': ('SMOKE_frcnn2', 'SMOKE', 'P0', 'smoke test EXP-015/017 (muestreo 512/2048 + rot90, 5 % train)',
                     merge_cfg(FRCNN, epochs=1, fraction=0.05, infer={'iou': 0.5},
                               tv_args={'workers': 4, 'eval_every': 1, 'max_hours': None, 'anchor_sizes': [16, 32, 64, 128, 256],
                                        'rpn_batch': 512, 'box_batch': 2048, 'rot90': True, 'min_size': 1024})),
    'exp015': ('EXP-015_frcnn_samp', 'EXP-015', 'P9', 'muestreo por imagen RPN 256->512 anclas, cabeza 512->2048 RoIs',
               merge_cfg(FRCNN2, tv_args={'rpn_batch': 512, 'box_batch': 2048})),
    'exp016': ('EXP-016_frcnn_anch16_1024', 'EXP-016', 'P9', 'entrada 1024 (en vez de 800)',
               merge_cfg(FRCNN2, tv_args={'min_size': 1024})),
    'exp017': ('EXP-017_frcnn_rot90', 'EXP-017', 'P9', 'aumento con giros aleatorios de 90 grados',
               merge_cfg(FRCNN2, tv_args={'rot90': True})),
    # Entrega 3 (DEC-011): pruebas recuperadas de las fases 1 y 2
    # EXP-005: imgsz 1024 on the best size so far (YOLO11s, EXP-002), same 2.1 h budget (fewer epochs at 1024 is
    # part of the factor). cache off: 6838 tiles at 1024^2 would take ~21 GB of the job's 48 GB in RAM.
    'exp005': ('EXP-005_yolo11s_1024', 'EXP-005', 'P1', 'imgsz 1024 (en vez de 640), talla s',
               merge_cfg(BASE, model='yolo11s', imgsz=1024, yolo_args={'cache': False})),
    # EXP-017b/c: 36 epochs instead of 18 (EXP-017's curve was still rising); with rot90 (b) and its control
    # without rot90 (c), so the effect of training longer and of the rotations can be separated
    'exp017b': ('EXP-017b_frcnn_rot90_36ep', 'EXP-017b', 'P10', '36 épocas (en vez de 18), con giros de 90°',
                merge_cfg(FRCNN2, epochs=36, tv_args={'rot90': True, 'max_hours': 2.6})),
    'exp017c': ('EXP-017c_frcnn_36ep', 'EXP-017c', 'P10', '36 épocas (en vez de 18), sin giros (control de EXP-017b)',
                merge_cfg(FRCNN2, epochs=36, tv_args={'max_hours': 2.6})),
    # EXP-030: size m at 1024 (one factor vs EXP-005: size; vs EXP-003: input). Budget 2.6 h because an epoch costs ~2.3x
    'exp030': ('EXP-030_yolo11m_1024', 'EXP-030', 'P10', 'talla m a 1024 (en vez de s, base EXP-005)',
               merge_cfg(BASE, model='yolo11m', imgsz=1024, yolo_args={'cache': False, 'time': 2.6})),
    # EXP-032: random 90° rotations for YOLO (x/y transpose p 0.5 after the default flips = full D4, CHG-022),
    # the YOLO analogue of EXP-017b. One factor vs EXP-030
    'exp032': ('EXP-032_yolo11m_1024_rot90', 'EXP-032', 'P10', 'giros de 90° (transposición p 0,5; base EXP-030)',
               merge_cfg(BASE, model='yolo11m', imgsz=1024, yolo_transpose=0.5,
                         yolo_args={'cache': False, 'time': 2.6})),
    # EXP-033: size l at 1024 with rot90 (one factor vs EXP-032: size m -> l). batch 8 because m at 1024 with batch 16
    # already peaks at 39 GB of the L40S's 48; Ultralytics accumulates gradients up to nbs=64, so the effective batch
    # is unchanged. Budget 3.4 h (~1.3x the cost per epoch of m)
    'exp033': ('EXP-033_yolo11l_1024_rot90', 'EXP-033', 'P10', 'talla l (en vez de m, base EXP-032)',
               merge_cfg(BASE, model='yolo11l', imgsz=1024, batch=8, yolo_transpose=0.5,
                         yolo_args={'cache': False, 'time': 3.4})),
    # EXP-034: second seed of EXP-030 and EXP-032, to separate the effect of rot90 (+0.55, n.s.) from run-to-run noise
    'exp030s1': ('EXP-030_yolo11m_1024_s1', 'EXP-034', 'P10', 'semilla 1 (réplica de EXP-030)',
                 merge_cfg(BASE, model='yolo11m', imgsz=1024, seed=1, yolo_args={'cache': False, 'time': 2.6})),
    'exp032s1': ('EXP-032_yolo11m_1024_rot90_s1', 'EXP-034', 'P10', 'semilla 1 (réplica de EXP-032)',
                 merge_cfg(BASE, model='yolo11m', imgsz=1024, seed=1, yolo_transpose=0.5,
                           yolo_args={'cache': False, 'time': 2.6})),
    # EXP-035 (IDEA-007): RT-DETR-L, a transformer detector (NMS-free, set prediction), for ensemble diversity.
    # One factor vs EXP-030 (YOLO11m 1024): the detector. Its recipe comes with it: AdamW lr 1e-4, wd 1e-4 [R16]
    # (Ultralytics 'auto' would pick SGD 0.01 for this many iterations) and no 0.1 bias warm-up. 300 queries (COCO
    # weights as they are): caps detections at 300/tile, 8/768 val tiles have more objects (3.3 % of objects).
    # time 3.4 h (as EXP-033): the smoke measured ~240 s/epoch, 2.6 h would give only ~36 epochs.
    'exp035': ('EXP-035_rtdetr_l_1024', 'EXP-035', 'P10', 'detector RT-DETR-L (en vez de YOLO11m, base EXP-030)',
               merge_cfg(BASE, model='rtdetr-l', imgsz=1024, batch=16,
                         yolo_args={'cache': False, 'time': 3.4, 'optimizer': 'AdamW', 'lr0': 1e-4,
                                    'weight_decay': 1e-4, 'warmup_bias_lr': 0.0})),
    # EXP-025 (IDEA-008): hard-negative oversampling. One factor vs EXP-030: the training list, where the 15 % of train
    # tiles with most background FPs of Truck/Building (EXP-030 on train, conf >= 0.25) appear twice
    # (tools/hard_negatives.py, CHG-025). Same wall-time budget (time 2.6), so about the same number of iterations.
    'exp025': ('EXP-025_yolo11m_1024_hn', 'EXP-025', 'P10', 'negativos difíciles: x2 el 15 % de tiles con más FP de fondo (base EXP-030)',
               merge_cfg(BASE, model='yolo11m', imgsz=1024, data='xview_det_hn.yaml',
                         yolo_args={'cache': False, 'time': 2.6})),
    'smoke_rtdetr': ('SMOKE_rtdetr_l', 'SMOKE', 'P0', 'smoke test de RT-DETR-L (5 % train, 2 épocas, 1024)',
                     merge_cfg(BASE, model='rtdetr-l', imgsz=1024, batch=8, epochs=2, fraction=0.05,
                               yolo_args={'cache': False, 'workers': 4, 'time': None, 'optimizer': 'AdamW',
                                          'lr0': 1e-4, 'weight_decay': 1e-4, 'warmup_bias_lr': 0.0})),
    'smoke_rot90': ('SMOKE_yolo11n_rot90', 'SMOKE', 'P0', 'smoke test de la transposición (5 % train, 2 épocas)',
                    merge_cfg(BASE, epochs=2, fraction=0.05, yolo_transpose=0.5,
                              yolo_args={'cache': False, 'workers': 4, 'time': None})),
}


def size_run(size_model):
    """P3: input resolution 1024 on the chosen size (EXP-005)."""
    return ('EXP-005_%s_1024' % size_model, 'EXP-005', 'P3', 'imgsz 1024 (objetos pequeños)',
            merge_cfg(BASE, model=size_model, imgsz=1024, batch=8))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        if name.startswith('exp005_'):
            spec = size_run(name.split('_', 1)[1])
        else:
            spec = RUNS[name]
        run(*spec)
