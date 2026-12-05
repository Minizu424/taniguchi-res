"""M1 vision: 物体抽出（design.md 3.3、DES-002〜DES-004）。

T-005 で Candidate と ExtractionResult を、T-007 で normalize_capture を、
T-009 で make_cutout を定義した。
"""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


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


def normalize_capture(image: np.ndarray, long_side: int = 1280) -> np.ndarray:
    """撮影画像を、縦横比を保って長辺が long_side になるよう拡大・縮小する（DES-002、9章 D-05）。

    入力は (H, W, 3) の uint8（BGR）。形式が違えば ValueError。
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an ndarray of shape (H, W, 3)")
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8")
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("image must not be empty")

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
