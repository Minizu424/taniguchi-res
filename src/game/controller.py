"""ゲームの流れ（DES-014）。

T-062 で、画面の状態 GameState（design.md 5章）と、描画用のスナップショット
GameView（design.md 3.3）のデータ型を定義した。
T-064 で、GameController の対戦の開始とカメラの失敗・再試行を、T-066 で撮影・確認・撮り直し・
候補の作成を実装した。選択・落下・判定・再対戦は T-068 以降で追加する。

対応REQ: REQ-001〜REQ-009
"""

import logging
import random
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

import numpy as np

from src.physics.world import Pose
from src.game.turn import TurnManager
from src.shape.piece_shape import PieceShape, build_piece_shape, make_thumbnail
from src.vision.extraction import normalize_capture

logger = logging.getLogger(__name__)

# カメラを起動できないときのメッセージ（AC-002-4）。文言は仮（requirements.md に定めがないため）
CAMERA_ERROR_MESSAGE = "カメラを起動できません。カメラの接続と使用の許可を確認して「再試行」を押してください"
# 物体が1つも見つからないときのメッセージ（AC-003-3）。文言は仮
NO_OBJECT_MESSAGE = "物体が見つかりません。無地の背景の上に物体を置いて撮り直してください"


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


class GameController:
    """ゲームの流れ（DES-014）。状態遷移は design.md 5章のとおり。

    Camera・Extractor・world_factory・rng はコンストラクタで受け取る（design.md 9章 D-04）。
    T-064 では、対戦の開始（start）、撮影画面のカメラ映像（tick）、カメラの失敗と再試行
    （retry_camera）を、T-066 では撮影（shoot）・確認（confirm_shot）・撮り直し（retake）を実装する。

    - カメラは start() で開き、開いたまま使う。開けないとき、または撮影画面で映像が取れなくなったとき
      CAMERA_ERROR に移る（AC-002-4）。
    - 再試行で開ければそのターンの撮影画面（CAMERA）に戻り、開けなければ CAMERA_ERROR のまま（AC-002-7）。
    - カメラの失敗・再試行ではターンプレイヤーを変えない（AC-002-8）。
    - 確定（confirm_shot）では Extractor → build_piece_shape → make_thumbnail で候補を作る。候補が1つでも
      SELECT にする（AC-004-3）。候補が0個、または抽出で予期しない例外が出たときは、メッセージを出して
      同じターンの撮影画面に戻る（AC-003-3、6章）。
    """

    def __init__(self, camera, extractor, world_factory: Callable, rng: random.Random, config) -> None:
        self._camera = camera
        self._extractor = extractor
        self._world_factory = world_factory
        self._config = config
        self._turn = TurnManager(rng)
        self._state = GameState.CAMERA
        self._started = False
        self._preview_frame: np.ndarray | None = None
        self._message: str | None = None
        self._shot_image: np.ndarray | None = None  # 確認中の撮影画像（正規化済み）
        self._candidate_shapes: list[PieceShape] = []  # 選択画面の候補（このターンに撮影したものだけ）
        self._thumbnails: list[np.ndarray] = []

    # --- 対戦の開始 ---

    def start(self) -> None:
        """アプリ起動時に呼ぶ。先攻を rng.choice([1, 2]) で決め、撮影画面を開く（AC-001-1, AC-002-5）。"""
        self._turn.start_match()
        self._started = True
        self._open_camera()

    # --- 毎フレーム ---

    def tick(self, dt: float) -> None:
        """毎フレーム M5 が呼ぶ。撮影画面ではカメラの最新の映像を取り込む（AC-002-1）。"""
        if not self._started:
            return
        if self._state == GameState.CAMERA:
            frame = self._camera.read()
            if frame is None:
                logger.warning("カメラの映像を取得できません")
                self._to_camera_error()
            else:
                self._preview_frame = frame

    # --- 撮影・確認・撮り直し ---

    def shoot(self) -> None:
        """CAMERA のとき、その時点のフレームを長辺1280に正規化して保持し、REVIEW にする（AC-002-2, D-05）。

        フレームが取れなければ CAMERA_ERROR にする（AC-002-4）。CAMERA 以外では無視する。
        """
        if self._state != GameState.CAMERA:
            return
        frame = self._camera.read()
        if frame is None:
            logger.warning("撮影時にカメラの映像を取得できません")
            self._to_camera_error()
            return
        self._shot_image = normalize_capture(frame, self._config.CAPTURE_LONG_SIDE)
        self._message = None
        self._state = GameState.REVIEW

    def retake(self) -> None:
        """REVIEW・SELECT のとき、撮影画像と候補をすべて破棄して同じターンの撮影画面に戻る
        （AC-002-3, AC-004-4）。ターンプレイヤーは変えない。ほかの状態では無視する。"""
        if self._state not in (GameState.REVIEW, GameState.SELECT):
            return
        self._discard_shot()
        self._message = None
        self._state = GameState.CAMERA

    def confirm_shot(self) -> None:
        """REVIEW のとき、撮影画像から候補を作る（AC-003-1, AC-004-1, AC-004-3）。ほかの状態では無視する。

        候補が1つ以上なら SELECT。0個（method == "none"）または抽出で予期しない例外が出たときは、
        メッセージを出して同じターンの撮影画面に戻る（AC-003-3、6章）。
        """
        if self._state != GameState.REVIEW:
            return
        shapes = self._make_candidate_shapes(self._shot_image)
        if not shapes:
            self._discard_shot()
            self._message = NO_OBJECT_MESSAGE
            self._state = GameState.CAMERA
            return
        self._candidate_shapes = shapes
        self._thumbnails = [make_thumbnail(shape) for shape in shapes]
        self._message = None
        self._state = GameState.SELECT

    def _make_candidate_shapes(self, image: np.ndarray) -> list[PieceShape]:
        """Extractor で候補を抽出し、ゲーム内形状にする。抽出の例外はログに出して候補0個として扱う（6章）。

        形状を作れない候補（輪郭が退化しているなど）は、ログに出して除く。
        """
        try:
            result = self._extractor.extract_candidates(image)
        except Exception:
            logger.exception("物体の抽出中に予期しない例外が発生しました")
            return []
        if result.method == "none":
            return []
        shapes = []
        for index, candidate in enumerate(result.candidates):
            try:
                shapes.append(build_piece_shape(candidate, self._config.SIZE_PARAMS))
            except ValueError:
                logger.exception("候補 %d からゲーム内形状を作れません", index)
        return shapes

    def _discard_shot(self) -> None:
        """撮影画像と候補を破棄する（AC-004-4）。"""
        self._shot_image = None
        self._candidate_shapes = []
        self._thumbnails = []

    # --- カメラの失敗と再試行 ---

    def retry_camera(self) -> None:
        """CAMERA_ERROR のとき、カメラの起動を再度試みる（AC-002-7）。それ以外の状態では無視する。

        対戦の状態（ターンプレイヤー）は変えない（AC-002-8）。
        """
        if self._state != GameState.CAMERA_ERROR:
            return
        self._open_camera()

    def _open_camera(self) -> None:
        """カメラを開き、成功なら CAMERA、失敗なら CAMERA_ERROR にする。"""
        if self._camera.open():
            self._state = GameState.CAMERA
            self._message = None
        else:
            logger.warning("カメラを起動できません")
            self._to_camera_error()

    def _to_camera_error(self) -> None:
        self._state = GameState.CAMERA_ERROR
        self._preview_frame = None
        self._message = CAMERA_ERROR_MESSAGE

    # --- 描画用のスナップショット ---

    def view(self) -> GameView:
        """描画用のスナップショット（design.md 3.3）。ターンプレイヤーは常に入れる（AC-001-3）。"""
        return GameView(
            state=self._state,
            turn_player=self._turn.turn_player,
            wins=self._turn.wins,
            preview_frame=self._preview_frame if self._state == GameState.CAMERA else None,
            shot_image=self._shot_image if self._state == GameState.REVIEW else None,
            thumbnails=list(self._thumbnails) if self._state == GameState.SELECT else [],
            message=self._message,
            view_top_y=0.0,
            held_piece=None,
            placed_pieces=[],
            remaining_seconds=None,
            time_warning=False,
            winner=None,
            result_message=None,
        )
