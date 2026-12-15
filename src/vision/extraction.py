"""M1 vision: 物体抽出（design.md 3.3、DES-002〜DES-004）。

T-005 で Candidate と ExtractionResult を、T-007 で normalize_capture を、
T-009 で make_cutout を、T-011 で Extractor のモデル読み込みと ModelLoadError を、
T-013 で従来手法による抽出を、T-015 で YOLO の推論（前処理と検出結果の読み出し）を、
T-016 で YOLO のマスクの復元と Candidate の作成を、
T-113 で FastSamParams と "fastsam" の値（CR-003）を、
T-115 で FastSAM-s による抽出と後処理（AC-003-9）を定義した。
"""

import dataclasses
import logging
import os
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 従来手法: 背景色との色の差（CIE Lab の距離 ΔE）がこの値を超える画素を物体とみなす。
# 仕様に定めがないため実装で決めた値（テスト画像で見直す。TBD-41 と同様）。
CLASSIC_COLOR_DIFF = 20.0
# 従来手法: 背景色を推定する外周の帯の幅（px）
CLASSIC_BORDER_PX = 4
# 従来手法: 2値化の後にノイズを除くモルフォロジー処理のカーネルの大きさ（px）
CLASSIC_MORPH_KERNEL = 5

# YOLO: モデルの入力の大きさ（px、正方形）。yolov8n-seg.onnx の入力 (1, 3, 640, 640) に合わせる
YOLO_INPUT_SIZE = 640
# YOLO: レターボックスの余白の色（ultralytics の前処理と同じ灰色）
YOLO_PAD_COLOR = (114, 114, 114)
# YOLO: 出力 output0 の各行の並び（箱4 + クラス80 + マスク係数32 = 116）
YOLO_NUM_CLASSES = 80
YOLO_NUM_COEFFS = 32
# YOLO: 重複した検出を除く NMS の IoU の閾値。仕様に定めがないため ultralytics の既定値 0.7 とした
YOLO_NMS_IOU = 0.7
# YOLO: マスクの確率をこの値で2値化する（ultralytics と同じ 0.5）
YOLO_MASK_THRESHOLD = 0.5

# FastSAM-s（CR-003）。出力は YOLOv8-seg と同じ形で、クラスは1つ（箱4＋信頼度1＋マスク係数32）
FASTSAM_NUM_CLASSES = 1
# 破片の統合 (d) に使わない「面のクラス」（COCO: person, chair, couch, bed, dining table, tv, laptop。DES-003）
FASTSAM_SURFACE_CLASSES = frozenset({0, 56, 57, 59, 60, 62, 63})
COCO_PERSON = 0
# 「撮影画像の縁に触れる」とみなす縁からの幅（px。DES-003）
FASTSAM_BORDER_PX = 2
# 破片の統合 (d): YOLO のマスクを広げる大きさと、まとめた領域のすき間を埋める大きさ（px。T-104 の検証の値。
# 仕様に定めがないため実装で決めた値）
FASTSAM_MERGE_DILATE = 15
FASTSAM_MERGE_CLOSE = 25


@dataclass
class YoloDetection:
    """YOLO の検出1つ（内部用。T-015）。"""

    box: tuple[float, float, float, float]  # (x, y, w, h)。撮影画像の座標
    score: float  # 信頼度（クラスごとの確率の最大値）
    class_id: int  # 最も確率の高いクラスの番号（COCO）
    coeffs: np.ndarray  # (32,) float32。マスク係数


@dataclass
class LetterboxParams:
    """撮影画像をモデルの入力へ写したときの倍率と余白（内部用）。入力座標 = 画像座標 × scale + pad。"""

    scale: float
    pad_x: int
    pad_y: int


def _letterbox_params(height: int, width: int, size: int = YOLO_INPUT_SIZE) -> LetterboxParams:
    """縦横比を保って size×size に収めるときの倍率と、中央に置くための余白を返す。"""
    scale = min(size / height, size / width)
    new_w, new_h = round(width * scale), round(height * scale)
    return LetterboxParams(scale=scale, pad_x=(size - new_w) // 2, pad_y=(size - new_h) // 2)


def _letterbox(image: np.ndarray, params: LetterboxParams, size: int = YOLO_INPUT_SIZE) -> np.ndarray:
    """撮影画像を縦横比を保って縮小し、灰色の余白で size×size にする（BGR のまま）。"""
    height, width = image.shape[:2]
    new_w, new_h = round(width * params.scale), round(height * params.scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), YOLO_PAD_COLOR, dtype=np.uint8)
    canvas[params.pad_y:params.pad_y + new_h, params.pad_x:params.pad_x + new_w] = resized
    return canvas


class ModelLoadError(Exception):
    """モデルファイルを読み込めないときに Extractor のコンストラクタが送出する（DES-003、6章）。"""


@dataclass
class Candidate:
    """撮影画像から抽出した物体の候補1つ（REQ-003）。"""

    mask: np.ndarray  # (H, W) uint8。撮影画像と同じ大きさ
    contour: np.ndarray  # (N, 2) float64。画像座標の輪郭（閉じた多角形、始点を末尾に重複させない）
    cutout: np.ndarray  # (h, w, 4) uint8。切り抜き画像（BGRA）
    bbox: tuple[int, int, int, int]  # (x, y, w, h)。画像座標
    source: Literal["fastsam", "yolo", "classic"]  # どの方法で得たか（破片をまとめた候補も "fastsam"。CR-003）
    score: float  # FastSAM・YOLO の信頼度。classic の場合は 1.0


@dataclass
class ExtractionResult:
    """物体抽出の結果（REQ-003）。"""

    candidates: list[Candidate]  # 0 個以上
    method: Literal["fastsam", "yolo", "classic", "none"]  # none は候補0個（AC-003-3）。yolo・classic は戻し（AC-003-6）


@dataclass
class FastSamParams:
    """FastSAM-s の抽出と後処理の値（AC-003-9、design.md 3.3）。M4 の config が持ち、Extractor に渡す。値は TBD-45。"""

    conf: float  # FastSAM の信頼度の下限
    nms_iou: float  # 重複した領域を除く NMS の IoU の閾値
    min_area_ratio: float  # 面積の下限（撮影画像に対する比。(a)）
    max_area_ratio: float  # 面積の上限（撮影画像に対する比。(a)）
    hand_inside_ratio: float  # 人のマスクの中に入る割合（(b)）
    contain_ratio: float  # 包含・破片の統合の割合（(c)(d)）
    edge_band: float  # 画面の端の帯の幅（撮影画像の幅・高さに対する比。(e)）
    max_candidates: int  # 候補の最大数（(f)）


def _check_bgr_image(image: np.ndarray) -> None:
    """(H, W, 3) の uint8 で、大きさが0でなければ何もしない。違えば ValueError。"""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an ndarray of shape (H, W, 3)")
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image must not be empty")


def normalize_capture(image: np.ndarray, long_side: int = 1280) -> np.ndarray:
    """撮影画像を、縦横比を保って長辺が long_side になるよう拡大・縮小する（DES-002、9章 D-05）。

    入力は (H, W, 3) の uint8（BGR）。形式が違えば ValueError。
    """
    _check_bgr_image(image)
    height, width = image.shape[:2]

    scale = long_side / max(height, width)
    if width >= height:
        new_w, new_h = long_side, max(1, round(height * scale))
    else:
        new_w, new_h = max(1, round(width * scale)), long_side
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def make_cutout(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """マスクの外接長方形で切り出した BGRA 画像と bbox (x, y, w, h) を返す（DES-004）。

    マスクの値が 255 の画素を物体とみなし、それ以外のアルファを 0 にする。
    image と mask の H, W が違う場合、マスクに 255 の画素がない場合は ValueError。
    """
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("image and mask must have the same height and width")
    inside = mask == 255
    if not np.any(inside):
        raise ValueError("mask has no pixel of value 255")

    ys = np.flatnonzero(np.any(inside, axis=1))
    xs = np.flatnonzero(np.any(inside, axis=0))
    x, y = int(xs[0]), int(ys[0])
    w, h = int(xs[-1]) - x + 1, int(ys[-1]) - y + 1

    cutout = np.empty((h, w, 4), dtype=np.uint8)
    cutout[:, :, :3] = image[y:y + h, x:x + w, :3]
    cutout[:, :, 3] = np.where(inside[y:y + h, x:x + w], 255, 0)
    return cutout, (x, y, w, h)


def _touches_border(mask: np.ndarray) -> bool:
    """マスクが撮影画像の縁から FASTSAM_BORDER_PX 以内にあるか。"""
    b = FASTSAM_BORDER_PX
    return bool(mask[:b].any() or mask[-b:].any() or mask[:, :b].any() or mask[:, -b:].any())


def _inside_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """マスク a の面積のうち、マスク b の中にある割合。"""
    a = a > 0
    return float((a & (b > 0)).sum()) / max(int(a.sum()), 1)


def _candidate_from_mask(image: np.ndarray, mask: np.ndarray, source: str, score: float) -> Candidate | None:
    """マスクの外側の輪郭のうち最も大きいもの1本で Candidate を作る。3点未満なら None。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = contour.reshape(-1, 2)
    if len(points) < 3:
        return None
    filled = np.zeros(mask.shape[:2], dtype=np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    cutout, bbox = make_cutout(image, filled)
    return Candidate(mask=filled, contour=points.astype(np.float64), cutout=cutout, bbox=bbox,
                     source=source, score=score)


def _fastsam_postprocess(
    image: np.ndarray,
    regions: list[Candidate],
    yolo: list[tuple[int, float, np.ndarray]],
    params: FastSamParams,
    score_min: float,
) -> list[Candidate]:
    """FastSAM の領域に AC-003-9 の後処理 (a)〜(f) を順に適用する（DES-003 手順2）。

    yolo は同じ撮影画像の YOLO の検出の (クラス番号, 信頼度, マスク) の一覧。信頼度 score_min 未満は使わない。
    """
    height, width = image.shape[:2]
    total = height * width
    yolo = [(cls, score, mask) for cls, score, mask in yolo if score >= score_min]

    def area(c: Candidate) -> int:
        return int(np.count_nonzero(c.mask))

    # (a) 面積
    cands = [c for c in regions if params.min_area_ratio <= area(c) / total <= params.max_area_ratio]

    # (b) 手の写り込み
    persons = [mask for cls, _, mask in yolo if cls == COCO_PERSON]
    cands = [c for c in cands if not any(_inside_ratio(c.mask, pm) >= params.hand_inside_ratio for pm in persons)]

    # (c) 包含関係
    areas = [area(c) for c in cands]
    drop: set[int] = set()
    for i, parent in enumerate(cands):
        children = [j for j, child in enumerate(cands)
                    if j != i and areas[j] < areas[i] and _inside_ratio(child.mask, parent.mask) >= params.contain_ratio]
        if len(children) >= 2 and _touches_border(parent.mask):
            drop.add(i)  # 机・マットなどの面
        else:
            drop.update(children)  # 物体の上の絵・模様・部品
    cands = [c for i, c in enumerate(cands) if i not in drop]

    # (d) 1つの物体が分かれた破片をまとめる
    dilate = np.ones((FASTSAM_MERGE_DILATE, FASTSAM_MERGE_DILATE), np.uint8)
    close = np.ones((FASTSAM_MERGE_CLOSE, FASTSAM_MERGE_CLOSE), np.uint8)
    for cls, score, ymask in yolo:
        if cls in FASTSAM_SURFACE_CLASSES:
            continue
        grown = cv2.dilate(ymask, dilate)
        parts = [c for c in cands if _inside_ratio(c.mask, grown) >= params.contain_ratio]
        if len(parts) < 2:
            continue
        union = np.zeros((height, width), dtype=np.uint8)
        for c in parts:
            union |= c.mask
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, close)
        merged = _candidate_from_mask(image, union, "fastsam", score)
        if merged is not None:
            cands = [c for c in cands if not any(c is p for p in parts)] + [merged]

    # (e) 画面の端で切れた物
    def cut_at_edge(c: Candidate) -> bool:
        if not _touches_border(c.mask):
            return False
        ys, xs = np.nonzero(c.mask)
        cx, cy = xs.mean() / width, ys.mean() / height
        band = params.edge_band
        return cx < band or cx > 1 - band or cy < band or cy > 1 - band

    cands = [c for c in cands if not cut_at_edge(c)]

    # (f) 面積の大きい順に max_candidates 個まで
    cands.sort(key=area, reverse=True)
    return cands[:params.max_candidates]


# 物体から人（手・顔）を切り離すとき、人のマスクを広げる大きさ（px。仕様外の修正で決めた値）
PERSON_CUT_DILATE = 5


def _split_containers(
    image: np.ndarray, parts: list[Candidate], contain_ratio: float, min_area: float,
) -> list[Candidate]:
    """手・顔の領域のうち、ほかの領域を含む大きな領域（近くの手と顔をまとめたものなど）を分ける（仕様外の修正）。

    大きな領域は除き、含まれる小さな領域を残す。大きな領域から小さな領域（PERSON_CUT_DILATE だけ広げる）を
    除いた残りは、つながった部分ごとに面積が min_area 以上なら候補にする（顔だけ見つかったときの手など）。
    """
    areas = [int(np.count_nonzero(p.mask)) for p in parts]
    kernel = np.ones((PERSON_CUT_DILATE, PERSON_CUT_DILATE), np.uint8)
    result: list[Candidate] = []
    for i, p in enumerate(parts):
        children = [q for j, q in enumerate(parts)
                    if j != i and areas[j] < areas[i] and _inside_ratio(q.mask, p.mask) >= contain_ratio]
        if not children:
            result.append(p)
            continue
        inner = np.zeros(p.mask.shape[:2], dtype=np.uint8)
        for q in children:
            inner |= q.mask
        rest = cv2.bitwise_and(p.mask, cv2.bitwise_not(cv2.dilate(inner, kernel)))
        count, labels = cv2.connectedComponents(rest)
        for label in range(1, count):
            piece = np.where(labels == label, 255, 0).astype(np.uint8)
            if np.count_nonzero(piece) < min_area:
                continue
            cand = _candidate_from_mask(image, piece, p.source, p.score)
            if cand is not None:
                result.append(cand)
    return result


def _separate_people(
    image: np.ndarray,
    objects: list[Candidate],
    regions: list[Candidate],
    yolo: list[tuple[int, float, np.ndarray]],
    params: FastSamParams,
    score_min: float,
) -> list[Candidate]:
    """手・顔を独立した候補にし、物体の候補からは切り離す（仕様外の修正）。

    - objects（後処理の済んだ物体の候補）から、人のマスクの画素を除く。小さくなりすぎたものは除く。
    - regions（FastSAM の領域）のうち、人の中に hand_inside_ratio 以上入るもの（手・顔）を候補にする。
      より大きい手・顔の領域の中に contain_ratio 以上入るものは重複として除く。
    - 手・顔の領域が1つも見つからない人は、人全体を1つの候補にする。
    返り値は 物体 → 手・顔 の順。
    """
    height, width = image.shape[:2]
    min_area = params.min_area_ratio * height * width
    persons = [(score, mask) for cls, score, mask in yolo if cls == COCO_PERSON and score >= score_min]
    if not persons:
        return list(objects)

    union = np.zeros((height, width), dtype=np.uint8)
    for _, mask in persons:
        union |= mask
    union = cv2.dilate(union, np.ones((PERSON_CUT_DILATE, PERSON_CUT_DILATE), np.uint8))

    result: list[Candidate] = []
    for c in objects:
        rest = cv2.bitwise_and(c.mask, cv2.bitwise_not(union))
        if np.count_nonzero(rest) < min_area:
            continue
        cut = c if np.array_equal(rest, c.mask) else _candidate_from_mask(image, rest, c.source, c.score)
        if cut is not None and np.count_nonzero(cut.mask) >= min_area:
            result.append(cut)

    parts: list[Candidate] = []
    for score, pmask in persons:
        mine = [r for r in regions
                if np.count_nonzero(r.mask) >= min_area and _inside_ratio(r.mask, pmask) >= params.hand_inside_ratio]
        if not mine:
            whole = _candidate_from_mask(image, pmask, "yolo", score)
            if whole is not None:
                parts.append(whole)
            continue
        parts.extend(mine)
    parts = _split_containers(image, parts, params.contain_ratio, min_area)
    parts.sort(key=lambda c: int(np.count_nonzero(c.mask)), reverse=True)
    kept: list[Candidate] = []
    for p in parts:
        if any(p is k for k in kept):
            continue
        if not any(_inside_ratio(p.mask, k.mask) >= params.contain_ratio for k in kept):
            kept.append(p)
    return result + kept[:params.max_candidates]


class Extractor:
    """撮影画像から物体の候補を抽出する（DES-003）。"""

    def __init__(
        self,
        model_path: str,
        score_min: float = 0.5,
        min_area_ratio: float = 0.01,
        fastsam_model_path: str | None = None,
        fastsam_params: FastSamParams | None = None,
    ):
        """YOLOv8n-seg（ONNX）と、渡されれば FastSAM-s（ONNX）を cv2.dnn で読み込む（DES-003）。

        読めなければ ModelLoadError（6章）。fastsam_model_path を渡して fastsam_params が None なら ValueError。
        """
        if fastsam_model_path is not None and fastsam_params is None:
            raise ValueError("fastsam_model_path を渡すときは fastsam_params も渡してください")
        self.model_path = model_path
        self.score_min = score_min
        self.min_area_ratio = min_area_ratio
        self.fastsam_model_path = fastsam_model_path
        self.fastsam_params = fastsam_params
        self._net = self._load_net(model_path)
        self._fastsam_net = self._load_net(fastsam_model_path) if fastsam_model_path is not None else None

    @staticmethod
    def _load_net(path: str) -> "cv2.dnn.Net":
        if not os.path.isfile(path):
            raise ModelLoadError(f"モデルファイルが見つかりません: {path}")
        try:
            net = cv2.dnn.readNetFromONNX(path)
        except cv2.error as e:
            logger.exception("モデルファイルを読み込めません: %s", path)
            raise ModelLoadError(f"モデルファイルを読み込めません: {path}") from e
        if net.empty():
            raise ModelLoadError(f"モデルファイルを読み込めません: {path}")
        return net

    def extract_candidates(self, image: np.ndarray) -> ExtractionResult:
        """正規化済みの撮影画像（BGR）から候補を抽出する（DES-003）。

        FastSAM-s を読み込んでいれば（CR-003）:
          FastSAM-s の領域に AC-003-9 の後処理を適用し、候補が残ればそれを返す（method="fastsam"）。
          残らなければ、下の手順の結果を返す（AC-003-6）。
        1. YOLO で信頼度 score_min 以上の候補があれば、それだけを返す（method="yolo"）。
        2. なければ従来手法で、面積が画像の min_area_ratio 以上の領域を返す（method="classic"）。
        3. どちらも0個なら method="none"。
        """
        _check_bgr_image(image)
        if self._fastsam_net is not None:
            yolo = self._yolo_masks(image)
            regions = self._fastsam_regions(image)
            candidates = _fastsam_postprocess(image, regions, yolo, self.fastsam_params, self.score_min)
            # 手・顔を独立した候補にし、物体からは切り離す（仕様外の修正）
            candidates = _separate_people(image, candidates, regions, yolo, self.fastsam_params, self.score_min)
            if candidates:
                return ExtractionResult(candidates=candidates, method="fastsam")
        yolo_candidates = self._extract_yolo(image)
        if yolo_candidates:
            return ExtractionResult(candidates=yolo_candidates, method="yolo")
        classic_candidates = self._extract_classic(image)
        if classic_candidates:
            return ExtractionResult(candidates=classic_candidates, method="classic")
        return ExtractionResult(candidates=[], method="none")

    def _fastsam_regions(self, image: np.ndarray) -> list[Candidate]:
        """FastSAM-s の推論を行い、領域ごとの Candidate（source="fastsam"）を返す（DES-003 手順1）。

        前処理・箱の読み出し・マスクの復元は YOLO と同じ。信頼度 conf 以上、NMS の IoU nms_iou。
        """
        params = self.fastsam_params
        height, width = image.shape[:2]
        lb = _letterbox_params(height, width)
        blob = cv2.dnn.blobFromImage(
            _letterbox(image, lb), scalefactor=1.0 / 255.0,
            size=(YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False,
        )
        self._fastsam_net.setInput(blob)
        output0, output1 = self._fastsam_net.forward(["output0", "output1"])

        rows = output0[0].T  # (8400, 37)
        scores = rows[:, 4]
        keep = scores >= params.conf
        rows, scores = rows[keep], scores[keep]
        if len(rows) == 0:
            return []
        cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        x1 = np.clip((cx - bw / 2 - lb.pad_x) / lb.scale, 0, width)
        y1 = np.clip((cy - bh / 2 - lb.pad_y) / lb.scale, 0, height)
        x2 = np.clip((cx + bw / 2 - lb.pad_x) / lb.scale, 0, width)
        y2 = np.clip((cy + bh / 2 - lb.pad_y) / lb.scale, 0, height)
        boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        indices = cv2.dnn.NMSBoxes(boxes, scores.astype(float).tolist(), params.conf, params.nms_iou)
        protos = output1[0]
        start = 4 + FASTSAM_NUM_CLASSES
        regions = []
        for i in np.array(indices).reshape(-1):
            x, y, w, h = boxes[i]
            if w <= 0 or h <= 0:
                continue
            det = YoloDetection(box=(x, y, w, h), score=float(scores[i]), class_id=0,
                                coeffs=rows[i, start:start + YOLO_NUM_COEFFS].astype(np.float32))
            candidate = self._yolo_candidate(image, det, protos)
            if candidate is not None:
                regions.append(dataclasses.replace(candidate, source="fastsam"))
        return regions

    def _yolo_masks(self, image: np.ndarray) -> list[tuple[int, float, np.ndarray]]:
        """YOLO の検出（信頼度 score_min 以上）の (クラス番号, 信頼度, マスク) の一覧（後処理 (b)(d) の補助）。"""
        detections, protos = self._yolo_detect(image)
        masks = []
        for det in detections:
            candidate = self._yolo_candidate(image, det, protos)
            if candidate is not None:
                masks.append((det.class_id, det.score, candidate.mask))
        return masks

    def _yolo_detect(self, image: np.ndarray) -> tuple[list[YoloDetection], np.ndarray]:
        """YOLO の推論を行い、信頼度 score_min 以上の検出の一覧とマスクのプロトタイプを返す（T-015）。

        - 前処理: レターボックスで 640×640 にし、RGB・0〜1 に変換する。
        - 出力 output0 (1, 116, 8400) から、箱 (cx, cy, w, h)・クラスごとの確率・マスク係数を読み出す。
        - 信頼度が score_min 未満の検出を除き、重複を NMS で除く。
        - 箱は撮影画像の座標に戻し、画像の範囲に収める。
        - プロトタイプは output1 の (32, 160, 160)（モデルの入力座標の 1/4）。T-016 でマスクの復元に使う。
        """
        _check_bgr_image(image)
        height, width = image.shape[:2]
        params = _letterbox_params(height, width)
        blob = cv2.dnn.blobFromImage(
            _letterbox(image, params), scalefactor=1.0 / 255.0,
            size=(YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        output0, output1 = self._net.forward(["output0", "output1"])

        rows = output0[0].T  # (8400, 116)
        class_scores = rows[:, 4:4 + YOLO_NUM_CLASSES]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(rows)), class_ids]
        keep = scores >= self.score_min
        rows, class_ids, scores = rows[keep], class_ids[keep], scores[keep]
        protos = output1[0]
        if len(rows) == 0:
            return [], protos

        # 箱 (cx, cy, w, h)（入力座標）→ (x, y, w, h)（撮影画像の座標）
        cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        x1 = (cx - bw / 2 - params.pad_x) / params.scale
        y1 = (cy - bh / 2 - params.pad_y) / params.scale
        x2 = (cx + bw / 2 - params.pad_x) / params.scale
        y2 = (cy + bh / 2 - params.pad_y) / params.scale
        x1, x2 = np.clip(x1, 0, width), np.clip(x2, 0, width)
        y1, y2 = np.clip(y1, 0, height), np.clip(y2, 0, height)

        boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        indices = cv2.dnn.NMSBoxes(boxes, scores.astype(float).tolist(), self.score_min, YOLO_NMS_IOU)
        detections = []
        for i in np.array(indices).reshape(-1):
            x, y, w, h = boxes[i]
            if w <= 0 or h <= 0:
                continue
            detections.append(YoloDetection(
                box=(x, y, w, h),
                score=float(scores[i]),
                class_id=int(class_ids[i]),
                coeffs=rows[i, 4 + YOLO_NUM_CLASSES:4 + YOLO_NUM_CLASSES + YOLO_NUM_COEFFS].astype(np.float32),
            ))
        return detections, protos

    def _extract_yolo(self, image: np.ndarray) -> list[Candidate]:
        """YOLO による抽出（AC-003-5、T-016）。検出ごとにマスクを復元し、Candidate を作る。

        マスクから外側の輪郭を取り出せない検出（空のマスク、3点未満の輪郭）は候補にしない。
        """
        detections, protos = self._yolo_detect(image)
        candidates = []
        for det in detections:
            candidate = self._yolo_candidate(image, det, protos)
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    def _yolo_candidate(self, image: np.ndarray, det: YoloDetection, protos: np.ndarray) -> Candidate | None:
        """検出1つのマスクを撮影画像の大きさに戻し、外側の輪郭1本と切り抜き画像を持つ Candidate を作る。"""
        height, width = image.shape[:2]
        params = _letterbox_params(height, width)

        # マスク係数 × プロトタイプ → シグモイド（160×160、モデルの入力座標の 1/4）
        n, ph, pw = protos.shape
        logits = (det.coeffs @ protos.reshape(n, -1)).reshape(ph, pw)
        prob = 1.0 / (1.0 + np.exp(-logits))

        # 入力座標 (640×640) に拡大し、レターボックスの余白を除いて撮影画像の大きさに戻す
        prob = cv2.resize(prob, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        new_w, new_h = round(width * params.scale), round(height * params.scale)
        prob = prob[params.pad_y:params.pad_y + new_h, params.pad_x:params.pad_x + new_w]
        prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
        binary = np.where(prob > YOLO_MASK_THRESHOLD, 255, 0).astype(np.uint8)

        # 検出の箱の外を除く（ultralytics と同じ）
        x, y, w, h = det.box
        x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x2, y2 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
        boxed = np.zeros_like(binary)
        boxed[y1:y2, x1:x2] = binary[y1:y2, x1:x2]

        # 外側の輪郭のうち最も大きいもの1本を使い、マスクはその輪郭を塗りつぶした領域にする
        contours, _ = cv2.findContours(boxed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            return None
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        cutout, bbox = make_cutout(image, mask)
        return Candidate(
            mask=mask,
            contour=points.astype(np.float64),
            cutout=cutout,
            bbox=bbox,
            source="yolo",
            score=det.score,
        )

    def _extract_classic(self, image: np.ndarray) -> list[Candidate]:
        """従来手法: 外周から背景色を推定し、色の差で2値化し、外側の輪郭ごとに候補を作る（AC-003-6）。"""
        height, width = image.shape[:2]
        lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

        b = min(CLASSIC_BORDER_PX, height, width)
        border = np.concatenate([
            lab[:b, :].reshape(-1, 3),
            lab[-b:, :].reshape(-1, 3),
            lab[:, :b].reshape(-1, 3),
            lab[:, -b:].reshape(-1, 3),
        ])
        background = np.median(border, axis=0)

        diff = np.linalg.norm(lab - background, axis=2)
        binary = np.where(diff > CLASSIC_COLOR_DIFF, 255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLASSIC_MORPH_KERNEL, CLASSIC_MORPH_KERNEL))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = self.min_area_ratio * height * width
        candidates = []
        for contour in contours:
            points = contour.reshape(-1, 2)
            if len(points) < 3:
                continue
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
            if np.count_nonzero(mask) < min_area:
                continue
            cutout, bbox = make_cutout(image, mask)
            candidates.append(Candidate(
                mask=mask,
                contour=points.astype(np.float64),
                cutout=cutout,
                bbox=bbox,
                source="classic",
                score=1.0,
            ))
        return candidates
