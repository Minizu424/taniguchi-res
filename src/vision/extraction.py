"""M1 vision: 物体抽出のデータ型（design.md 3.3、DES-003）。

T-005 では Candidate と ExtractionResult のみを定義する。
"""

from dataclasses import dataclass
from typing import Literal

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
