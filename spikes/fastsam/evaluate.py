"""CR-003 の比較（T-104 のスパイク）。現在 / A 案 / B 案（後処理なし）/ B' 案（後処理あり）を、
参照用の外接長方形（ground_truth.json）と比べて数える。

使い方（リポジトリのルートで。アプリと同じ Python で動く）:
    python3 -I spikes/fastsam/evaluate.py <FastSAM-s.onnx のパス> <出力フォルダ>
（感度の確認は python3 -I spikes/fastsam/sweep.py <FastSAM-s.onnx のパス>）
"""
import glob, json, os, sys, time
import cv2, numpy as np

REPO = os.getcwd()
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "spikes", "fastsam"))
from src.vision.extraction import Extractor, normalize_capture
from src.game import config
import pipeline as P

FASTSAM, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ex = Extractor(config.MODEL_PATH)
net = cv2.dnn.readNetFromONNX(FASTSAM)
GT = json.load(open(os.path.join(REPO, "spikes", "fastsam", "ground_truth.json")))


def iou_mask(a, b):
    a = a > 0; b = b > 0
    return (a & b).sum() / max((a | b).sum(), 1)


def method_a(img):
    y = ex._extract_yolo(img); c = ex._extract_classic(img)
    return y + [k for k in c if all(iou_mask(k.mask, j.mask) < 0.5 for j in y)]


def method_b(img):
    H, W = img.shape[:2]
    dets, protos = P.fastsam_raw(net, img)
    cands = [c for c in (ex._yolo_candidate(img, d, protos) for d in dets) if c is not None]
    cands = [c for c in cands if 0.01 <= np.count_nonzero(c.mask) / (H * W) <= 0.5]
    cands.sort(key=lambda c: -np.count_nonzero(c.mask))
    kept = []
    for c in cands:
        if any(P.inside(c.mask, k.mask) >= 0.8 for k in kept):
            continue
        kept.append(c)
    return kept


METHODS = {"current": lambda img: ex.extract_candidates(img).candidates, "A": method_a, "B": method_b,
           "B'": lambda img: P.extract(ex, net, img)}


def box_iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def score(cands, gts):
    """目的の物体ごとに IoU 最大の候補を1つ割り当てる（貪欲法）。IoU 0.5 以上で検出、0.75 以上で切り抜きが良いとする。"""
    pairs = sorted(((box_iou(c.bbox, g), ci, gi) for ci, c in enumerate(cands) for gi, g in enumerate(gts)), reverse=True)
    used_c, used_g, res = set(), set(), {}
    for v, ci, gi in pairs:
        if v < 0.5 or ci in used_c or gi in used_g:
            continue
        used_c.add(ci); used_g.add(gi); res[gi] = v
    return res, len(cands) - len(used_c)


files = sorted(glob.glob("data/test_images/extraction/*.jpg")) + sorted(glob.glob("data/test_images/extraction_extra/*.png"))
img0 = normalize_capture(cv2.imread(files[0]))
for f in METHODS.values():
    f(img0)
rows, sheet, per_image = {m: {"det": 0, "good": 0, "junk": 0, "gt": 0, "t": []} for m in METHODS}, [], {}
groups = {g: {m: {"det": 0, "good": 0, "junk": 0, "gt": 0, "t": []} for m in METHODS} for g in ("orig", "extra")}
for path in files:
    name = os.path.basename(path).split(".")[0]
    grp = "extra" if name.startswith("extra") else "orig"
    img = normalize_capture(cv2.imread(path)); H, W = img.shape[:2]
    gts = GT[name]; per_image[name] = {}; tiles = []
    for m, f in METHODS.items():
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); cands = f(img); ts.append(time.perf_counter() - t0)
        res, junk = score(cands, gts)
        for acc in (rows[m], groups[grp][m]):
            acc["gt"] += len(gts); acc["det"] += len(res); acc["good"] += sum(v >= 0.75 for v in res.values())
            acc["junk"] += junk; acc["t"].append(float(np.median(ts)))
        per_image[name][m] = {"found": [round(res.get(i, 0.0), 2) for i in range(len(gts))], "junk": junk,
                              "n": len(cands), "ms": round(1000 * float(np.median(ts)))}
        v = (img * 0.55).astype(np.uint8)
        for g in gts:
            cv2.rectangle(v, (g[0], g[1]), (g[0] + g[2], g[1] + g[3]), (255, 255, 255), 2)
        for i, c in enumerate(cands):
            col = [(0, 0, 255), (255, 80, 0), (0, 200, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0)][i % 6]
            v[c.mask > 0] = (0.5 * img[c.mask > 0] + 0.5 * np.array(col)).astype(np.uint8)
            cv2.drawContours(v, [c.contour.astype(np.int32).reshape(-1, 1, 2)], -1, col, 5)
        v = cv2.resize(v, (320, 240))
        cv2.putText(v, f"{name} {m} n={len(cands)} junk={junk}", (4, 18), 0, 0.5, (0, 255, 255), 1)
        tiles.append(v)
    sheet.append(np.hstack(tiles))
for k in range(0, len(sheet), 6):
    cv2.imwrite(os.path.join(OUT, f"eval_{k // 6 + 1}.jpg"), np.vstack(sheet[k:k + 6]), [cv2.IMWRITE_JPEG_QUALITY, 80])
json.dump(per_image, open(os.path.join(OUT, "eval.json"), "w"), indent=1)
print("method | group | detected/targets | good cutout | junk | mean ms | max ms")
for g in ("orig", "extra"):
    for m in METHODS:
        a = groups[g][m]
        print(f"{m} | {g} | {a['det']}/{a['gt']} | {a['good']} | {a['junk']} | {1000*np.mean(a['t']):.0f} | {1000*np.max(a['t']):.0f}")
for m in METHODS:
    a = rows[m]
    print(f"{m} | all | {a['det']}/{a['gt']} | {a['good']} | {a['junk']} | {1000*np.mean(a['t']):.0f} | {1000*np.max(a['t']):.0f}")
