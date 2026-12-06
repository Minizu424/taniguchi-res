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


def decimate_contour(points: np.ndarray, max_points: int = 300) -> np.ndarray:
    """輪郭の点列 (N, 2) の頂点を、順序を保って max_points 点以下に間引く（DES-005、AC-005-2, AC-005-11）。

    - N <= max_points なら、すべての点をそのまま（コピーで）返す（AC-005-2）。
    - N > max_points なら、k = 0, 1, …, max_points−1 について ⌊k × N / max_points⌋ 番目の点を選ぶ（AC-005-11）。
    - 凸包化・その他の簡略化は行わない。
    - 点列が (N, 2) でない場合、N < 3 の場合は ValueError。
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be an array of shape (N, 2)")
    n = len(points)
    if n < 3:
        raise ValueError(f"points must have at least 3 points (got {n})")
    if n <= max_points:
        return points.copy()
    indices = (np.arange(max_points) * n) // max_points
    return points[indices].copy()


def _check_polygon(points: np.ndarray) -> np.ndarray:
    """多角形の頂点列を (N, 2) float64 にして返す。形が違う、または N < 3 なら ValueError（DES-006）。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be an array of shape (N, 2)")
    if len(points) < 3:
        raise ValueError(f"points must have at least 3 points (got {len(points)})")
    return points


def polygon_area(points: np.ndarray) -> float:
    """多角形の面積の絶対値（px²）を返す（DES-006、AC-005-6, AC-005-10）。

    頂点の向き（時計回り・反時計回り）によらない。凹形状もそのまま扱う（座標から面積を求める公式）。
    点列が (N, 2) でない場合、N < 3 の場合は ValueError。
    """
    points = _check_polygon(points)
    # 平行移動しても面積は変わらないため、桁落ちを抑えるよう最初の頂点を原点に寄せてから計算する
    p = points - points[0]
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


# max_length で一度に距離を計算する行数（メモリ使用量を抑えるため）
_MAX_LENGTH_CHUNK = 512


def max_length(points: np.ndarray) -> float:
    """任意の2頂点間の距離の最大値（px）を返す（DES-006、AC-005-7, AC-005-10）。回転・向きで変わらない。

    点列が (N, 2) でない場合、N < 3 の場合は ValueError。
    """
    points = _check_polygon(points)
    best_sq = 0.0
    for start in range(0, len(points), _MAX_LENGTH_CHUNK):
        diff = points[start:start + _MAX_LENGTH_CHUNK, None, :] - points[None, :, :]
        best_sq = max(best_sq, float(np.max(np.einsum("ijk,ijk->ij", diff, diff))))
    return float(np.sqrt(best_sq))
