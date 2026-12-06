"""ゲームの流れ（DES-014）。

T-062 では、画面の状態 GameState（design.md 5章）と、描画用のスナップショット
GameView（design.md 3.3）のデータ型だけを定義する。GameController は T-064 以降で実装する。

対応REQ: REQ-001〜REQ-009
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from src.physics.world import Pose
from src.shape.piece_shape import PieceShape


class GameState(Enum):
    """画面の状態（design.md 5章）。"""

    CAMERA_ERROR = auto()  # カメラを起動できない（AC-002-4, AC-002-7）
    CAMERA = auto()  # 撮影画面（AC-002-1）
    REVIEW = auto()  # 撮影画像の確認（AC-002-2, AC-002-3）
    SELECT = auto()  # 候補の選択（REQ-004）
    SCROLLING = auto()  # ターン開始時のスクロール（AC-006-9, AC-006-24, AC-006-28）
    AIMING = auto()  # 落下前の位置・角度の調整（REQ-006）
    SIMULATING = auto()  # 落下後の物理演算と判定（REQ-007, REQ-008）
    RESULT = auto()  # 勝敗表示（AC-008-3, AC-008-10）


@dataclass(frozen=True)
class GameView:
    """M4 が毎フレーム作り、M5 が描画に使うスナップショット（design.md 3.3。読み取り専用）。"""

    state: GameState
    turn_player: int  # 1 または 2
    wins: tuple[int, int]  # (プレイヤー1, プレイヤー2) の勝利数
    preview_frame: np.ndarray | None  # 撮影画面のカメラ映像（BGR）
    shot_image: np.ndarray | None  # 確認中の撮影画像（BGR）
    thumbnails: list[np.ndarray]  # 選択画面のサムネイル（BGRA）
    message: str | None  # 「物体が見つかりません」「カメラを起動できません」など
    view_top_y: float  # 現在の表示範囲の上端（ワールド座標）
    held_piece: tuple[PieceShape, Pose] | None  # 落下前のオブジェクト
    placed_pieces: list[tuple[PieceShape, Pose]]  # 物理演算中・積まれたオブジェクト
    remaining_seconds: int | None  # 残り時間（切り上げ済みの整数秒。AC-006-13）
    time_warning: bool  # 残り5秒以下なら True（AC-006-27）
    winner: int | None  # 勝者（RESULT のときのみ）
    result_message: str | None  # 「オブジェクトが床に落ちたため崩壊しました」（AC-008-10）
