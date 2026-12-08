"""CR-003 spike: compare current / A / B(FastSAM-s). Spike only; not part of the app."""
import sys, glob, os, time, json, cv2, numpy as np
REPO = sys.argv[1]; OUT = sys.argv[2]; FASTSAM = sys.argv[3]
sys.path.insert(0, REPO)
from src.vision.extraction import (Extractor, normalize_capture, YoloDetection, _letterbox, _letterbox_params,
                                   YOLO_INPUT_SIZE, YOLO_NUM_COEFFS)
from src.game import config

FS_CONF = 0.4        # ultralytics FastSAM の既定の信頼度
FS_NMS_IOU = 0.7
MIN_AREA = 0.01      # 画像の 1%（AC-003-6 と同じ）
MAX_AREA = 0.5       # 画像の 50% を超える領域は背景（机）とみなす
CONTAIN = 0.8        # 8割以上が他の候補の中にある領域は、その物体の一部（絵・模様）とみなす
OVERLAP_IOU = 0.5    # A 案の重なりの閾値

ex = Extractor(os.path.join(REPO, config.MODEL_PATH) if not os.path.isabs(config.MODEL_PATH) else config.MODEL_PATH)
fs = cv2.dnn.readNetFromONNX(FASTSAM)

def iou(a, b):
    a = a > 0; b = b > 0
    return (a & b).sum() / max((a | b).sum(), 1)

def method_a(img):
    y = ex._extract_yolo(img); c = ex._extract_classic(img)
    return y + [k for k in c if all(iou(k.mask, j.mask) < OVERLAP_IOU for j in y)]

def method_b(img):
    H, W = img.shape[:2]
    p = _letterbox_params(H, W)
    blob = cv2.dnn.blobFromImage(_letterbox(img, p), 1 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False)
    fs.setInput(blob)
    o0, o1 = fs.forward(["output0", "output1"])
    rows = o0[0].T
    scores = rows[:, 4]
    keep = scores >= FS_CONF
    rows, scores = rows[keep], scores[keep]
    cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    x1 = np.clip((cx - bw / 2 - p.pad_x) / p.scale, 0, W); x2 = np.clip((cx + bw / 2 - p.pad_x) / p.scale, 0, W)
    y1 = np.clip((cy - bh / 2 - p.pad_y) / p.scale, 0, H); y2 = np.clip((cy + bh / 2 - p.pad_y) / p.scale, 0, H)
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idx = np.array(cv2.dnn.NMSBoxes(boxes, scores.astype(float).tolist(), FS_CONF, FS_NMS_IOU)).reshape(-1)
    cands = []
    for i in idx:
        det = YoloDetection(box=tuple(boxes[i]), score=float(scores[i]), class_id=0,
                            coeffs=rows[i, 5:5 + YOLO_NUM_COEFFS].astype(np.float32))
        c = ex._yolo_candidate(img, det, o1[0])
        if c is None: continue
        r = np.count_nonzero(c.mask) / (H * W)
        if MIN_AREA <= r <= MAX_AREA: cands.append(c)
    cands.sort(key=lambda c: -np.count_nonzero(c.mask))
    kept = []
    for c in cands:  # 大きい順。8割以上が既に残した候補の中にあるものは除く
        a = c.mask > 0; n = a.sum()
        if any((a & (k.mask > 0)).sum() / n >= CONTAIN for k in kept): continue
        kept.append(c)
    return kept

methods = {"current": lambda img: ex.extract_candidates(img).candidates, "A": method_a, "B": method_b}
files = sorted(glob.glob(f"{REPO}/data/test_images/extraction/*.jpg")) + sorted(glob.glob(f"{REPO}/data/test_images/extraction_extra/*.png"))
for f in methods.values(): f(normalize_capture(cv2.imread(files[0])))  # warm-up
report = {}; rows_img = []
for path in files:
    name = os.path.basename(path).split(".")[0]
    img = normalize_capture(cv2.imread(path)); H, W = img.shape[:2]
    report[name] = {}; tiles = []
    for m, f in methods.items():
        ts = []
        for _ in range(3):
            t = time.perf_counter(); cands = f(img); ts.append(time.perf_counter() - t)
        report[name][m] = {"time": float(np.median(ts)), "cands": [
            {"i": i, "src": c.source, "area%": round(100 * np.count_nonzero(c.mask) / (H * W), 1), "bbox": [int(v) for v in c.bbox]} for i, c in enumerate(cands)]}
        v = (img * 0.55).astype(np.uint8)
        for i, c in enumerate(cands):
            col = [(0, 0, 255), (255, 80, 0), (0, 200, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)][i % 6]
            v[c.mask > 0] = (0.5 * img[c.mask > 0] + 0.5 * np.array(col)).astype(np.uint8)
            cv2.drawContours(v, [c.contour.astype(np.int32).reshape(-1, 1, 2)], -1, col, 5)
            x, y, w, h = c.bbox
            cv2.putText(v, str(i), (x + 10, y + 60), 0, 2.2, (255, 255, 255), 6); cv2.putText(v, str(i), (x + 10, y + 60), 0, 2.2, col, 3)
        v = cv2.resize(v, (420, int(420 * H / W)))
        v = cv2.copyMakeBorder(v, 0, 315 - v.shape[0], 0, 0, cv2.BORDER_CONSTANT) if v.shape[0] < 315 else v[:315]
        cv2.putText(v, f"{name} {m} n={len(cands)}", (6, 26), 0, 0.75, (0, 255, 255), 2)
        tiles.append(v)
    rows_img.append(np.hstack(tiles))
for k in range(0, len(rows_img), 5):
    cv2.imwrite(f"{OUT}/sheet_{k // 5 + 1}.jpg", np.vstack(rows_img[k:k + 5]), [cv2.IMWRITE_JPEG_QUALITY, 80])
json.dump(report, open(f"{OUT}/report.json", "w"), indent=1, ensure_ascii=False)
for m in methods:
    t = [report[n][m]["time"] for n in report]; c = [len(report[n][m]["cands"]) for n in report]
    print(f"{m}: mean {np.mean(t)*1000:.0f} ms, max {np.max(t)*1000:.0f} ms, candidates total {sum(c)}")
