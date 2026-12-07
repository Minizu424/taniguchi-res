"""M3 physics: NFR-003 のテスト用の配置ファイルの読み込み（design.md DES-010）。

- T-043: load_layout

ファイル形式（UTF-8 の JSON）:
    {"pieces": [{"vertices": [[x, y], ...], "x": 640.0, "y": 500.0, "angle_deg": 0.0}, ...]}
頂点は重心を原点とした px。最後の要素が落とすオブジェクト。
"""

import json
import numbers

import numpy as np

from src.physics.world import Pose, _signed_area
from src.shape.piece_shape import PieceShape

# 配置ファイルのオブジェクトには切り抜き画像がないため、空の画像（1×1 の透明な BGRA）を入れる
_EMPTY_CUTOUT_SHAPE = (1, 1, 4)


def _vertices(value, index: int) -> np.ndarray:
    """JSON の vertices を (M, 2) float64 の ndarray にする。形式が違う・M < 3 なら ValueError。"""
    try:
        vertices = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"pieces[{index}].vertices が数値の配列ではありません") from e
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError(f"pieces[{index}].vertices は [[x, y], ...] の形にしてください")
    if len(vertices) < 3:
        raise ValueError(
            f"pieces[{index}].vertices の頂点数は3以上にしてください（{len(vertices)} 個）"
        )
    return vertices


def _number(piece: dict, key: str, index: int) -> float:
    """piece[key] を float にする。ない・数値でないなら ValueError。"""
    if key not in piece:
        raise ValueError(f"pieces[{index}] に {key} がありません")
    value = piece[key]
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"pieces[{index}].{key} が数値ではありません")
    return float(value)


def _max_length(vertices: np.ndarray) -> float:
    """任意の2頂点間の距離の最大値（px）。"""
    diff = vertices[:, None, :] - vertices[None, :, :]
    return float(np.sqrt(np.max(np.einsum("ijk,ijk->ij", diff, diff))))


def _piece_shape(vertices: np.ndarray) -> PieceShape:
    """頂点列から PieceShape を作る（T-042 の PR で合意した案A）。

    area は面積の絶対値、length は任意の2頂点間の距離の最大値を M3 の中で計算する。
    配置ファイルの頂点はすでに px なので scale = 1.0、切り抜き画像はないので空の画像にする。
    """
    return PieceShape(
        vertices=vertices,
        area=abs(_signed_area(vertices)),
        length=_max_length(vertices),
        scale=1.0,
        cutout=np.zeros(_EMPTY_CUTOUT_SHAPE, dtype=np.uint8),
        centroid_in_cutout=(0.0, 0.0),
    )


def load_layout(path: str) -> list[tuple[PieceShape, Pose]]:
    """テスト用の配置ファイル（JSON）を読み、(形状, 位置・角度) のリストを返す（DES-010、NFR-003）。

    要素の順番はファイルの pieces と同じで、最後の要素が落とすオブジェクト。
    形式が違う（JSON として読めない、pieces がない・空、頂点数が3未満など）なら ValueError。
    """
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)  # JSON として読めない・UTF-8 でない場合も ValueError のサブクラスが出る
        except ValueError as e:
            raise ValueError(f"配置ファイルを JSON として読めません: {path}") from e

    if not isinstance(data, dict) or "pieces" not in data:
        raise ValueError("配置ファイルに pieces がありません")
    pieces = data["pieces"]
    if not isinstance(pieces, list) or not pieces:
        raise ValueError("pieces は1個以上のオブジェクトのリストにしてください")

    result = []
    for index, piece in enumerate(pieces):
        if not isinstance(piece, dict):
            raise ValueError(f"pieces[{index}] がオブジェクトではありません")
        if "vertices" not in piece:
            raise ValueError(f"pieces[{index}] に vertices がありません")
        shape = _piece_shape(_vertices(piece["vertices"], index))
        pose = Pose(
            x=_number(piece, "x", index),
            y=_number(piece, "y", index),
            angle_deg=_number(piece, "angle_deg", index),
        )
        result.append((shape, pose))
    return result
