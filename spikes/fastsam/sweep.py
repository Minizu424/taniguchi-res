import sys, os, glob, json, cv2, numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "spikes/fastsam")
from src.vision.extraction import Extractor, normalize_capture
from src.game import config
import pipeline as P
ex = Extractor(config.MODEL_PATH); net = cv2.dnn.readNetFromONNX(sys.argv[1])
GT = json.load(open("spikes/fastsam/ground_truth.json"))
def box_iou(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0])); ih = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
    i = iw*ih; return i / (a[2]*a[3] + b[2]*b[3] - i)
files = sorted(glob.glob("data/test_images/extraction/*.jpg")) + sorted(glob.glob("data/test_images/extraction_extra/*.png"))
imgs = {os.path.basename(f).split(".")[0]: normalize_capture(cv2.imread(f)) for f in files}
base = {k: getattr(P, k) for k in ("MIN_AREA", "EDGE_BAND", "CONTAIN", "HAND_INSIDE", "FS_CONF")}
def run():
    det = junk = 0
    for n, img in imgs.items():
        c = P.extract(ex, net, img); gts = GT[n]
        pairs = sorted(((box_iou(x.bbox, g), i, j) for i, x in enumerate(c) for j, g in enumerate(gts)), reverse=True)
        uc, ug = set(), set()
        for v, i, j in pairs:
            if v >= 0.5 and i not in uc and j not in ug: uc.add(i); ug.add(j)
        det += len(ug); junk += len(c) - len(uc)
    return det, junk
print("base", run())
for k, vals in {"MIN_AREA": [0.0025, 0.01], "EDGE_BAND": [0.0, 0.1, 0.2], "CONTAIN": [0.7, 0.9], "HAND_INSIDE": [0.4, 0.8], "FS_CONF": [0.3, 0.5]}.items():
    for v in vals:
        setattr(P, k, v); print(k, v, run()); setattr(P, k, base[k])
