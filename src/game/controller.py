"""ゲームの流れ（DES-014）。

T-062 で、画面の状態 GameState（design.md 5章）と、描画用のスナップショット
GameView（design.md 3.3）のデータ型を定義した。
T-064 で、GameController の対戦の開始とカメラの失敗・再試行を、T-066 で撮影・確認・撮り直し・
候補の作成を、T-068 で候補の選択・ターン開始時のスクロール・落下前の操作の中継を、T-070 で落下・
静止・ターン交代を、T-072 で崩壊と勝敗を、T-074 で再対戦を実装した。T-092 で GameView に
各オブジェクトを落としたプレイヤー（placed_players。CR-001、AC-001-6）を追加した。

対応REQ: REQ-001〜REQ-009
"""

import logging
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

import numpy as np

from src.physics.world import Pose
from src.game.aim import AimController
from src.game.scroll import ViewScroller
from src.game.turn import TurnManager
from src.shape.piece_shape import PieceShape, build_piece_shape, make_thumbnail
from src.vision.extraction import normalize_capture

logger = logging.getLogger(__name__)

# カメラを起動できないときのメッセージ（AC-002-4）。文言は仮（requirements.md に定めがないため）
CAMERA_ERROR_MESSAGE = "カメラを起動できません。カメラの接続と使用の許可を確認して「再試行」を押してください"
# 物体が1つも見つからないときのメッセージ（AC-003-3）。文言は仮
NO_OBJECT_MESSAGE = "物体が見つかりません。無地の背景の上に物体を置いて撮り直してください"
# 崩壊したときに勝敗と併せて出すメッセージ（AC-008-10。文言は tasks.md T-071 による）
COLLAPSE_MESSAGE = "オブジェクトが床に落ちたため崩壊しました"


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
    # placed_pieces と同じ順の、各オブジェクトを落としたプレイヤー（1 または 2。AC-001-6）。
    # 既存の呼び出しを変えずに済むよう、省略時は空のリストにする
    placed_players: list[int] = field(default_factory=list)


class GameController:
    """ゲームの流れ（DES-014）。状態遷移は design.md 5章のとおり。

    Camera・Extractor・world_factory・rng はコンストラクタで受け取る（design.md 9章 D-04）。
    T-064 では、対戦の開始（start）、撮影画面のカメラ映像（tick）、カメラの失敗と再試行
    （retry_camera）を、T-066 では撮影（shoot）・確認（confirm_shot）・撮り直し（retake）を、
    T-068 では候補の選択（select_candidate）・スクロール・落下前の操作の中継を、T-070 では落下・静止・
    ターン交代を、T-072 では崩壊と勝敗を、T-074 では再対戦（rematch）を実装する。

    - カメラは start() で開き、開いたまま使う。開けないとき、または撮影画面で映像が取れなくなったとき
      CAMERA_ERROR に移る（AC-002-4）。
    - 再試行で開ければそのターンの撮影画面（CAMERA）に戻り、開けなければ CAMERA_ERROR のまま（AC-002-7）。
    - カメラの失敗・再試行ではターンプレイヤーを変えない（AC-002-8）。
    - 確定（confirm_shot）では Extractor → build_piece_shape → make_thumbnail で候補を作る。候補が1つでも
      SELECT にする（AC-004-3）。候補が0個、または抽出で予期しない例外が出たときは、メッセージを出して
      同じターンの撮影画面に戻る（AC-003-3、6章）。
    - 候補を選ぶと AimController を作り、タワーとの余白が足りなければ SCROLLING で表示範囲を上へ動かして
      から AIMING にする（AC-006-9, AC-006-24）。スクロール中は操作を無視し、計時しない（AC-006-28）。
    - 落下前のオブジェクトの位置は、AimController ではゲーム画面座標、GameView ではワールド座標
      （world_y = screen_y + view_top_y。design.md 3.2・3.3）で扱う。
    - 落下操作または時間切れで、その時点の位置・角度から add_piece する。2ターン目以降は先に resume()
      で物理演算を再開する（AC-006-4, AC-006-14, AC-007-6）。
    - SIMULATING では物理演算を進め、静止したら freeze() してターンを交代し、次のターンの撮影画面に
      する（AC-001-2, AC-002-5, AC-007-6）。表示範囲は変えない（AC-006-23）。
    - SIMULATING で床に触れたら、静止を待たずに崩壊とし、ターンプレイヤーを敗者として RESULT にする
      （AC-008-1, AC-008-3, AC-008-8, AC-009-4）。RESULT では再対戦以外の操作を受け付けない（AC-008-4）。
    - 再対戦では、新しいワールドを作って積まれたオブジェクトと撮影済みの物体をすべて破棄し、表示範囲を
      初期値に戻し、先攻を決め直して撮影画面から始める。勝利数は保持する（AC-009-1〜AC-009-3, AC-009-5）。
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
        self._world = None  # PhysicsWorld（start で作る）
        self._view_top_y = 0.0  # 表示範囲の上端のワールド y（design.md 3.2）
        self._scroller = ViewScroller(config.MIN_GAP, config.SCROLL_SECONDS)
        self._held_shape: PieceShape | None = None
        self._aim: AimController | None = None
        self._placed_shapes: dict[int, PieceShape] = {}  # add_piece の ID → 形状
        self._placed_players: dict[int, int] = {}  # add_piece の ID → 落としたプレイヤー（AC-001-6）
        self._winner: int | None = None
        self._result_message: str | None = None

    # --- 対戦の開始 ---

    def start(self) -> None:
        """アプリ起動時に呼ぶ。先攻を rng.choice([1, 2]) で決め、撮影画面を開く（AC-001-1, AC-002-5）。"""
        self._reset_match()
        self._started = True
        self._open_camera()

    def rematch(self) -> None:
        """RESULT のとき、新しい対戦を始める（AC-009-1, AC-009-2）。ほかの状態では無視する。

        積まれたオブジェクト・撮影済みの物体をすべて破棄し、先攻を決め直して撮影画面にする（AC-001-1）。
        勝利数は保持する（AC-009-3, AC-009-5）。カメラは開いたままで、映像が取れなければ次の tick で
        CAMERA_ERROR になる（AC-002-4）。
        """
        if self._state != GameState.RESULT:
            return
        self._reset_match()
        self._state = GameState.CAMERA

    def _reset_match(self) -> None:
        """対戦の状態を初期化する（勝利数は TurnManager が保持する）。"""
        self._turn.start_match()
        self._world = self._world_factory()  # 新しいワールド（土台と床だけ）
        self._placed_shapes = {}
        self._placed_players = {}
        self._view_top_y = 0.0  # design.md 3.2 の初期値
        self._discard_shot()
        self._aim = None
        self._held_shape = None
        self._preview_frame = None
        self._message = None
        self._winner = None
        self._result_message = None

    # --- 毎フレーム ---

    def tick(self, dt: float) -> None:
        """毎フレーム M5 が呼ぶ。撮影画面ではカメラの最新の映像を取り込む（AC-002-1）。"""
        if not self._started:
            return
        if self._state == GameState.SCROLLING:
            self._view_top_y = self._scroller.update(dt)
            if not self._scroller.is_scrolling():
                self._state = GameState.AIMING  # 計時は AIMING の最初の update から（AC-006-13）
        elif self._state == GameState.AIMING:
            if self._aim.update(dt):  # 落下操作または時間切れ（AC-006-4, AC-006-14）
                self._drop_held_piece()
        elif self._state == GameState.SIMULATING:
            self._world.step(dt)
            # 床との接触（崩壊）は静止を待たずに判定する。静止より優先する（AC-008-1, AC-008-8）
            if self._world.has_floor_contact():
                self._collapse()
            elif self._world.is_settled():
                self._finish_turn()
        elif self._state == GameState.CAMERA:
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

    # --- 候補の選択とスクロール ---

    def select_candidate(self, index: int) -> None:
        """SELECT のとき、index 番目の候補を落下前のオブジェクトにする（AC-004-2, AC-005-1）。

        タワーの最上部との余白が MIN_GAP 未満なら SCROLLING、それ以外は AIMING にする（AC-006-9）。
        ほかの状態では無視する。

        Raises:
            ValueError: SELECT のとき、index が候補の範囲外。
        """
        if self._state != GameState.SELECT:
            return
        if isinstance(index, bool) or not 0 <= index < len(self._candidate_shapes):
            raise ValueError(f"index は 0〜{len(self._candidate_shapes) - 1}: {index!r}")
        shape = self._candidate_shapes[index]
        self._discard_shot()  # このターンのほかの候補は使わない（AC-002-6）
        self._held_shape = shape
        drop_y = float(self._config.DROP_CENTROID_SCREEN_Y)
        self._aim = AimController(shape, drop_y, self._config)
        piece_bottom_offset = float(np.max(shape.vertices[:, 1]))  # 角度0の重心から下端まで
        target = self._scroller.plan(self._view_top_y, self._world.tower_top_y(), piece_bottom_offset, drop_y)
        if target != self._view_top_y:
            self._scroller.start(self._view_top_y, target)
            self._state = GameState.SCROLLING
        else:
            self._state = GameState.AIMING

    # --- 落下前の操作（AIMING のときだけ AimController に中継する。AC-006-28） ---

    def drag_start(self, x: float, y: float) -> None:
        if self._state == GameState.AIMING:
            self._aim.drag_start(x, y)

    def drag_move(self, x: float, y: float) -> None:
        if self._state == GameState.AIMING:
            self._aim.drag_move(x, y)

    def drag_end(self) -> None:
        if self._state == GameState.AIMING:
            self._aim.drag_end()

    def key_move(self, direction: int, is_repeat: bool) -> None:
        if self._state == GameState.AIMING:
            self._aim.key_move(direction, is_repeat)

    def rotate_key(self, direction: int, pressed: bool, is_repeat: bool) -> None:
        if self._state == GameState.AIMING:
            self._aim.rotate_key(direction, pressed, is_repeat)

    def wheel(self, angle_delta_y: int) -> None:
        if self._state == GameState.AIMING:
            self._aim.wheel(angle_delta_y)

    def drop(self) -> None:
        """落下操作（AC-006-4）。次の tick で落下する。"""
        if self._state == GameState.AIMING:
            self._aim.request_drop()

    # --- 落下とターン交代 ---

    def _drop_held_piece(self) -> None:
        """落下前のオブジェクトを、その時点の位置・角度（ワールド座標）で物理演算に加える（AC-006-4）。

        2ターン目以降は、止めていた物理演算を先に再開する（AC-007-6）。
        """
        shape, pose = self._held_piece_world()
        if self._placed_shapes:
            self._world.resume()
        piece_id = self._world.add_piece(shape, pose)
        self._placed_shapes[piece_id] = shape
        self._placed_players[piece_id] = self._turn.turn_player
        self._aim = None
        self._held_shape = None
        self._state = GameState.SIMULATING

    def _finish_turn(self) -> None:
        """崩壊なしで判定が確定したとき、物理演算を止めてターンを交代し、撮影画面にする
        （AC-001-2, AC-002-5, AC-007-6）。カメラは開いたままで、映像が取れなければ次の tick で
        CAMERA_ERROR になる（AC-002-4）。"""
        self._world.freeze()
        self._turn.next_turn()
        self._preview_frame = None
        self._message = None
        self._state = GameState.CAMERA

    def _collapse(self) -> None:
        """崩壊したとき、ターンプレイヤーを敗者・もう一方を勝者とし、勝者の勝利数を1増やして RESULT にする
        （AC-008-3, AC-008-10, AC-009-4）。表示範囲は変えない（AC-008-10）。

        RESULT の間は物理演算を進めず、崩壊を判定した時点の位置で表示する。
        """
        self._winner = self._turn.finish(self._turn.turn_player)
        self._result_message = COLLAPSE_MESSAGE
        self._state = GameState.RESULT

    def _placed_pieces(self) -> list[tuple[PieceShape, Pose]]:
        """物理演算中・積まれたオブジェクト（ワールド座標）。"""
        if self._world is None:
            return []
        return [(self._placed_shapes[piece_id], pose) for piece_id, pose in self._world.poses().items()]

    def _placed_players_list(self) -> list[int]:
        """_placed_pieces と同じ順の、各オブジェクトを落としたプレイヤー（AC-001-6）。"""
        if self._world is None:
            return []
        return [self._placed_players[piece_id] for piece_id in self._world.poses()]

    def _held_piece_world(self) -> tuple[PieceShape, Pose] | None:
        """落下前のオブジェクトを、ワールド座標の Pose で返す（design.md 3.2）。"""
        if self._state not in (GameState.SCROLLING, GameState.AIMING) or self._aim is None:
            return None
        screen = self._aim.pose()
        return self._held_shape, Pose(screen.x, screen.y + self._view_top_y, screen.angle_deg)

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
        aiming = self._state == GameState.AIMING
        return GameView(
            state=self._state,
            turn_player=self._turn.turn_player,
            wins=self._turn.wins,
            preview_frame=self._preview_frame if self._state == GameState.CAMERA else None,
            shot_image=self._shot_image if self._state == GameState.REVIEW else None,
            thumbnails=list(self._thumbnails) if self._state == GameState.SELECT else [],
            message=self._message,
            view_top_y=self._view_top_y,
            held_piece=self._held_piece_world(),
            placed_pieces=self._placed_pieces(),
            placed_players=self._placed_players_list(),
            remaining_seconds=self._aim.remaining_seconds() if aiming else None,
            time_warning=self._aim.time_warning() if aiming else False,
            winner=self._winner if self._state == GameState.RESULT else None,
            result_message=self._result_message if self._state == GameState.RESULT else None,
        )
