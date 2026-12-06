"""M2 shape: 輪郭からゲーム内形状を作る（design.md 3.3、DES-005〜DES-008）。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from src.vision.extraction import Candidate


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


def _polygon_centroid(points: np.ndarray) -> np.ndarray:
    """多角形の面としての重心 (x, y) を返す（design.md D-12。頂点の座標の平均ではない）。面積が0なら ValueError。"""
    origin = points[0]
    p = points - origin  # 桁落ちを抑えるため、最初の頂点を原点に寄せて計算する
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    signed_area = cross.sum() / 2.0
    if signed_area == 0.0:
        raise ValueError("polygon has zero area")
    cx = ((x + x1) * cross).sum() / (6.0 * signed_area)
    cy = ((y + y1) * cross).sum() / (6.0 * signed_area)
    return np.array([cx, cy]) + origin


def build_piece_shape(candidate: "Candidate", params: SizeParams) -> PieceShape:
    """候補と大きさのパラメータから、ゲーム内形状を作る（DES-007、AC-005-1〜AC-005-11）。

    1. decimate_contour で頂点を max_vertices 点以下にする（AC-005-2, AC-005-11）。
    2. 頂点に base_scale を掛ける（AC-005-4）。
    3. 面積が area_min 未満・area_max 超なら、面積がその値に等しくなるよう縦横同じ倍率で拡大・縮小する（AC-005-5, AC-005-6）。
    4. 次に、長さが length_min 未満・length_max 超なら、長さがその値に等しくなるよう拡大・縮小する（AC-005-7, AC-005-8。長さを優先）。
    5. 面としての重心（D-12）を原点に平行移動し、切り抜き画像を最終倍率で拡大・縮小する。
       centroid_in_cutout は、拡大・縮小後の切り抜き画像の左上を原点とした重心の位置（px、3.3）。

    輪郭の点数が3未満、または面積が0（すべての点が一直線上）なら ValueError。
    """
    points = decimate_contour(np.asarray(candidate.contour, dtype=np.float64), params.max_vertices)
    points = _check_polygon(points)

    contour_area = polygon_area(points)
    contour_length = max_length(points)
    if contour_area <= 0.0 or contour_length <= 0.0:
        raise ValueError("contour has zero area")

    # 手順2: 基準倍率
    scale = params.base_scale
    # 手順3: 面積の制限（面積は倍率の2乗で変わる）
    area = contour_area * scale ** 2
    if area < params.area_min:
        scale *= np.sqrt(params.area_min / area)
    elif area > params.area_max:
        scale *= np.sqrt(params.area_max / area)
    # 手順4: 長さの制限（長さを優先する。面積は範囲外になってよい）
    length = contour_length * scale
    if length < params.length_min:
        scale *= params.length_min / length
    elif length > params.length_max:
        scale *= params.length_max / length
    scale = float(scale)

    # 手順5: 面としての重心を原点に平行移動する
    centroid = _polygon_centroid(points)
    vertices = (points - centroid) * scale

    # 切り抜き画像を最終倍率で拡大・縮小する
    src_h, src_w = candidate.cutout.shape[:2]
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    cutout = cv2.resize(candidate.cutout, (new_w, new_h), interpolation=interpolation)

    # 輪郭の座標は撮影画像の画素の番号（画素 i の中心）なので、切り抜き画像の左上の角からの位置は (i + 0.5 − bbox の左上)
    bx, by = candidate.bbox[0], candidate.bbox[1]
    centroid_in_cutout = (
        float((centroid[0] + 0.5 - bx) * scale),
        float((centroid[1] + 0.5 - by) * scale),
    )

    return PieceShape(
        vertices=vertices,
        area=polygon_area(vertices),
        length=max_length(vertices),
        scale=scale,
        cutout=cutout,
        centroid_in_cutout=centroid_in_cutout,
    )


def make_thumbnail(shape: PieceShape) -> np.ndarray:
    """選択画面のサムネイル（BGRA）を返す（DES-008、AC-004-1, AC-004-5）。

    shape.cutout はすでにゲーム内と同じ倍率（scale）で拡大・縮小されているため、そのまま（コピーで）返す。
    これにより、サムネイルはゲーム内と同じ縮尺（px と同じピクセル数）になり、候補どうしの大きさの比が
    ゲーム内オブジェクトの大きさの比と一致する。表示倍率（ウィンドウの拡大・縮小）は M5 が全体に一律に掛ける。
    """
    return shape.cutout.copy()
