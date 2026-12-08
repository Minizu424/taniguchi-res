"""CR-003 B 案の後処理の試作（T-104 のスパイク。アプリ本体では使わない）。

FastSAM-s を主軸にし、YOLO と従来手法を補助に使う。
  1. FastSAM-s で領域を出す（信頼度 FS_CONF 以上、NMS）
  2. 面積で絞る（画像の MIN_AREA 以上 MAX_AREA 以下）
  3. 手を除く: YOLO の person（信頼度 0.5 以上）のマスクの中に HAND_INSIDE 以上入る領域を除く
  4. 包含関係: ほかの領域を CONTAIN 以上含む「親」について、親が画像の縁に触れていて子が2つ以上なら
     親を（机・マットなどの面）、それ以外は子を（物体の上の絵・模様・部品）除く
  5. 破片の統合: YOLO の物体（人・家具などの面のクラスを除く、信頼度 0.5 以上）のマスクに、
     CONTAIN 以上入る領域が2つ以上あれば、それらを1つにまとめる（マグカップの持ち手など）
  6. 画面の端の切れ端を除く: 画像の縁に触れ、かつ重心が外周 EDGE_BAND の帯の中にある領域を除く
  7. 面積の大きい順に MAX_CANDIDATES 個まで
  8. 1つも残らなければ、今の方式（YOLO → 従来手法）に戻す
"""
import cv2
import numpy as np

from src.vision.extraction import (Candidate, YoloDetection, make_cutout, _letterbox, _letterbox_params,
                                   YOLO_INPUT_SIZE, YOLO_NUM_COEFFS)

FS_CONF = 0.4
FS_NMS_IOU = 0.7
MIN_AREA = 0.005
MAX_AREA = 0.5
HAND_INSIDE = 0.6
CONTAIN = 0.8
EDGE_BAND = 0.15
MAX_CANDIDATES = 8
YOLO_MERGE_SCORE = 0.5
# 面・背景・人とみなして、破片の統合に使わない COCO のクラス
SURFACE_CLASSES = {0, 56, 57, 59, 60, 62, 63}  # person, chair, couch, bed, dining table, tv, laptop
PERSON = 0


def fastsam_raw(net, img):
    H, W = img.shape[:2]
    p = _letterbox_params(H, W)
    blob = cv2.dnn.blobFromImage(_letterbox(img, p), 1 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False)
    net.setInput(blob)
    o0, o1 = net.forward(["output0", "output1"])
    rows = o0[0].T
    scores = rows[:, 4]
    keep = scores >= FS_CONF
    rows, scores = rows[keep], scores[keep]
    cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    x1 = np.clip((cx - bw / 2 - p.pad_x) / p.scale, 0, W); x2 = np.clip((cx + bw / 2 - p.pad_x) / p.scale, 0, W)
    y1 = np.clip((cy - bh / 2 - p.pad_y) / p.scale, 0, H); y2 = np.clip((cy + bh / 2 - p.pad_y) / p.scale, 0, H)
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idx = np.array(cv2.dnn.NMSBoxes(boxes, scores.astype(float).tolist(), FS_CONF, FS_NMS_IOU)).reshape(-1)
    dets = [YoloDetection(box=tuple(boxes[i]), score=float(scores[i]), class_id=0,
                          coeffs=rows[i, 5:5 + YOLO_NUM_COEFFS].astype(np.float32)) for i in idx]
    return dets, o1[0]


def candidate_from_mask(img, mask, source, score):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    pts = contour.reshape(-1, 2)
    if len(pts) < 3:
        return None
    m = np.zeros_like(mask)
    cv2.drawContours(m, [contour], -1, 255, thickness=cv2.FILLED)
    cutout, bbox = make_cutout(img, m)
    return Candidate(mask=m, contour=pts.astype(np.float64), cutout=cutout, bbox=bbox, source=source, score=score)


def touches_border(m):
    return bool(m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any())


def inside(a, b):
    """a のうち b の中にある割合"""
    a = a > 0
    return (a & (b > 0)).sum() / max(a.sum(), 1)


def extract(ex, net, img, stats=None):
    H, W = img.shape[:2]
    stats = stats if stats is not None else {}
    dets, protos = fastsam_raw(net, img)
    cands = [c for c in (ex._yolo_candidate(img, d, protos) for d in dets) if c is not None]
    stats["raw"] = len(cands)
    # 2. 面積
    cands = [c for c in cands if MIN_AREA <= np.count_nonzero(c.mask) / (H * W) <= MAX_AREA]
    stats["after_area"] = len(cands)
    # YOLO（補助）
    ydets, yprotos = ex._yolo_detect(img)
    ycands = [(d, ex._yolo_candidate(img, d, yprotos)) for d in ydets]
    ycands = [(d, c) for d, c in ycands if c is not None]
    persons = [c.mask for d, c in ycands if d.class_id == PERSON]
    # 3. 手
    cands = [c for c in cands if not any(inside(c.mask, pm) >= HAND_INSIDE for pm in persons)]
    stats["after_hand"] = len(cands)
    # 4. 包含関係
    drop = set()
    for i, parent in enumerate(cands):
        children = [j for j, c in enumerate(cands) if j != i and
                    np.count_nonzero(c.mask) < np.count_nonzero(parent.mask) and inside(c.mask, parent.mask) >= CONTAIN]
        if len(children) >= 2 and touches_border(parent.mask):
            drop.add(i)  # 画像の縁まで広がり、物体を2つ以上含む → 机・マットなどの面
        else:
            drop.update(children)  # 物体の上の絵・模様・部品
    cands = [c for i, c in enumerate(cands) if i not in drop]
    stats["after_contain"] = len(cands)
    # 5. 破片の統合（YOLO の物体のマスクに2つ以上入る領域をまとめる）
    for d, yc in ycands:
        if d.class_id in SURFACE_CLASSES or d.score < YOLO_MERGE_SCORE:
            continue
        ymask = cv2.dilate(yc.mask, np.ones((15, 15), np.uint8))
        parts = [c for c in cands if inside(c.mask, ymask) >= CONTAIN]
        if len(parts) >= 2:
            union = np.zeros((H, W), np.uint8)
            for c in parts:
                union |= c.mask
            union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
            merged = candidate_from_mask(img, union, "yolo", d.score)
            if merged is not None:
                cands = [c for c in cands if not any(c is p for p in parts)] + [merged]
    stats["after_merge"] = len(cands)
    # 6. 画面の端の切れ端
    def edge_junk(c):
        if not touches_border(c.mask):
            return False
        ys, xs = np.nonzero(c.mask)
        cx, cy = xs.mean() / W, ys.mean() / H
        return cx < EDGE_BAND or cx > 1 - EDGE_BAND or cy < EDGE_BAND or cy > 1 - EDGE_BAND
    cands = [c for c in cands if not edge_junk(c)]
    stats["after_edge"] = len(cands)
    # 7. 上限
    cands.sort(key=lambda c: -np.count_nonzero(c.mask))
    cands = cands[:MAX_CANDIDATES]
    # 8. 戻し
    if not cands:
        stats["fallback"] = True
        return ex.extract_candidates(img).candidates
    return cands
