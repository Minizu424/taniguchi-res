"""M2 shape: 輪郭からゲーム内形状を作る（design.md 3.3、DES-005〜DES-008）。"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SizeParams:
    """大きさのパラメータ。M4 の config が持ち、M2 に渡す（design.md 3.3、REQ-005）。"""

    base_scale: float  # 〈基準倍率〉（TBD-27。試遊で決定）
    area_min: float  # px²
    area_max: float  # px²
    length_min: float  # px
    length_max: float  # px
    max_vertices: int = 300


@dataclass
class PieceShape:
    """ゲーム内形状。M2 が作る（design.md 3.3、REQ-005）。"""

    vertices: np.ndarray  # (M, 2) float64。重心を原点とした頂点列（px）。M <= 300
    area: float  # px²
    length: float  # 頂点間の最大距離（px）
    scale: float  # 画像のピクセル → px の最終倍率
    cutout: np.ndarray  # (h, w, 4) uint8。描画用の切り抜き画像（scale を適用済み）
    centroid_in_cutout: tuple[float, float]  # 切り抜き画像の中での重心の位置
