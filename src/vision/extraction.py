"""M1 vision: 物体抽出（design.md 3.3、DES-002〜DES-004）。

T-005 で Candidate と ExtractionResult を、T-007 で normalize_capture を、
T-009 で make_cutout を、T-011 で Extractor のモデル読み込みと ModelLoadError を、
T-013 で従来手法による抽出を定義した。YOLO による抽出は T-015・T-016 で実装する。
"""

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


class ModelLoadError(Exception):
    """モデルファイルを読み込めないときに Extractor のコンストラクタが送出する（DES-003、6章）。"""


@dataclass
class Candidate:
    """撮影画像から抽出した物体の候補1つ（REQ-003）。"""

    mask: np.ndarray  # (H, W) uint8。撮影画像と同じ大きさ
    contour: np.ndarray  # (N, 2) float64。画像座標の輪郭（閉じた多角形、始点を末尾に重複させない）
    cutout: np.ndarray  # (h, w, 4) uint8。切り抜き画像（BGRA）
    bbox: tuple[int, int, int, int]  # (x, y, w, h)。画像座標
    source: Literal["yolo", "classic"]  # どちらの方法で得たか
    score: float  # YOLO の信頼度。classic の場合は 1.0


@dataclass
class ExtractionResult:
    """物体抽出の結果（REQ-003）。"""

    candidates: list[Candidate]  # 0 個以上
    method: Literal["yolo", "classic", "none"]  # none は候補0個（AC-003-3）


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


class Extractor:
    """撮影画像から物体の候補を抽出する（DES-003）。"""

    def __init__(self, model_path: str, score_min: float = 0.5, min_area_ratio: float = 0.01):
        """YOLOv8n-seg（ONNX）を cv2.dnn で読み込む。読めなければ ModelLoadError（6章）。"""
        self.model_path = model_path
        self.score_min = score_min
        self.min_area_ratio = min_area_ratio
        if not os.path.isfile(model_path):
            raise ModelLoadError(f"モデルファイルが見つかりません: {model_path}")
        try:
            net = cv2.dnn.readNetFromONNX(model_path)
        except cv2.error as e:
            logger.exception("モデルファイルを読み込めません: %s", model_path)
            raise ModelLoadError(f"モデルファイルを読み込めません: {model_path}") from e
        if net.empty():
            raise ModelLoadError(f"モデルファイルを読み込めません: {model_path}")
        self._net = net

    def extract_candidates(self, image: np.ndarray) -> ExtractionResult:
        """正規化済みの撮影画像（BGR）から候補を抽出する（DES-003）。

        1. YOLO で信頼度 score_min 以上の候補があれば、それだけを返す（method="yolo"）。
        2. なければ従来手法で、面積が画像の min_area_ratio 以上の領域を返す（method="classic"）。
        3. どちらも0個なら method="none"。
        """
        _check_bgr_image(image)
        yolo_candidates = self._extract_yolo(image)
        if yolo_candidates:
            return ExtractionResult(candidates=yolo_candidates, method="yolo")
        classic_candidates = self._extract_classic(image)
        if classic_candidates:
            return ExtractionResult(candidates=classic_candidates, method="classic")
        return ExtractionResult(candidates=[], method="none")

    def _extract_yolo(self, image: np.ndarray) -> list[Candidate]:
        """YOLO による抽出。T-015・T-016 で実装するまでは常に「検出なし」とする（T-013 の完了条件）。"""
        return []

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
