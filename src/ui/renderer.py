"""各画面の描画（DES-016）。

T-078 では、撮影（CAMERA）・撮影画像の確認（REVIEW）・カメラ起動失敗（CAMERA_ERROR）の画面と、
すべての画面に出すターンプレイヤー・勝利数の表示を描く。T-079 で選択（SELECT）の画面を追加した。
T-080 でゲーム画面（SCROLLING・AIMING・SIMULATING・RESULT の背景）を、T-082 で勝敗の表示と
「再対戦」ボタンを追加した。勝敗の表示中も表示範囲は変えず、そのときの view_top_y で描く（AC-008-10）。
T-095（CR-001）で、プレイヤーの色（1 = 赤、2 = 青）による次の表示を追加した（requirements.md 4章 ①②④⑥）。
- ヘッダーのターンプレイヤーの表示を、その色の帯（バッジ）の上に文字の高さ 40px で描く（AC-001-7）。
- 対戦中（勝敗の表示中を除く）は、ゲーム画面の外周をターンプレイヤーの色の枠で囲む（AC-001-7）。
- オブジェクトの縁を、落としたプレイヤー（落下前ならターンプレイヤー）の色で描く（AC-001-6）。
- 残り5秒以下の間、残り時間の数字を、数字が変わるたびに大きくしてから元の大きさに戻す（AC-006-29）。
T-096（CR-001）で、EffectTracker（DES-018）の演出を描くようにした（requirements.md 4章 ⑤⑦）。
- first_player・turn: 画面の中央にプレイヤーの色の帯を横から滑り込ませ、「先攻はプレイヤーN！」
  「プレイヤーNのターン！」を大きく出す（AC-001-5）。
- safe: 「セーフ！」を、はずむように大きくしてから消す（AC-008-12）。
- collapse: ゲーム画面を揺らし「崩壊！」を出す。この間は勝敗のパネルと「再対戦」ボタンを描かない（AC-008-13）。
- confetti: 勝敗のパネルの後ろに、勝者の色の紙吹雪を降らせる（AC-009-7）。
T-109 で、撮影・確認・選択の画面の右側に「今の盤面」（積まれたオブジェクト・土台・床の縮小表示）を出す
ようにした。カメラの映像・撮影画像・サムネイル・ボタンは左側に寄せた（requirements.md・design.md には
未記載。tasks.md T-109）。

ゲーム画面では、ワールド座標（design.md 3.2）の土台・床・オブジェクトを
screen_y = world_y − view_top_y で画面に置く。GameView の held_piece・placed_pieces の Pose は
ワールド座標として扱う（3.3 で Pose は重心のワールド座標と定義されているため）。
オブジェクトは切り抜き画像を「重心の画面座標 − centroid_in_cutout」に置き、重心のまわりに
angle_deg（右回りが正）だけ回して描く（D-10、3.3）。

ボタンはゲーム画面座標の長方形として描き、クリックの判定（button_at）もゲーム画面座標で行う。
ボタンが押されたときに呼ぶ GameController のメソッド名を Button.action に、引数を Button.args に持つ。
選択画面のサムネイルも、select_candidate(番号) を呼ぶボタンとして扱う。
Renderer はゲームのルール（判定・状態遷移）を持たず、GameView を描くだけである。

対応REQ: REQ-001（AC-001-3）、REQ-002（AC-002-1〜AC-002-4, AC-002-7）、REQ-003（AC-003-1, AC-003-3）、
REQ-004（AC-004-1〜AC-004-5）、REQ-005（AC-005-1）、REQ-006（AC-006-7, AC-006-13, AC-006-27）、
REQ-008（AC-008-3, AC-008-5, AC-008-10, AC-008-11）、REQ-009（AC-009-1, AC-009-3）、
REQ-009（AC-009-3）、NFR-004（NFR-004-2）、CR-001: REQ-001（AC-001-5, AC-001-6, AC-001-7）、REQ-006（AC-006-29）、
REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）
"""

import math
import random
import time
from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF

from src.game import config
from src.game.controller import GameState, GameView
from src.shape.piece_shape import PieceShape
from src.physics.world import Pose
from src.ui.coords import LetterboxTransform
from src.ui.effects import COLLAPSE, CONFETTI, FIRST_PLAYER, SAFE, TURN, Effect

BAR_COLOR = QColor(0, 0, 0)  # 余りの黒い帯（NFR-004-2）
GAME_BACKGROUND_COLOR = QColor(235, 235, 235)  # ゲーム画面の背景
HEADER_COLOR = QColor(50, 50, 60)  # 上部の帯（ターンプレイヤー・勝利数）
HEADER_TEXT_COLOR = QColor(255, 255, 255)
TEXT_COLOR = QColor(30, 30, 30)
MESSAGE_COLOR = QColor(200, 30, 30)
IMAGE_BACKGROUND_COLOR = QColor(40, 40, 40)  # 映像・撮影画像の余白
BUTTON_COLOR = QColor(60, 110, 200)
BUTTON_TEXT_COLOR = QColor(255, 255, 255)
THUMBNAIL_CELL_COLOR = QColor(255, 255, 255)  # サムネイルの枠の背景
THUMBNAIL_BORDER_COLOR = QColor(150, 150, 150)
SKY_COLOR = QColor(215, 232, 245)  # ゲーム画面の背景
BASE_COLOR = QColor(150, 105, 70)  # 土台
BASE_EDGE_COLOR = QColor(95, 65, 40)
FLOOR_COLOR = QColor(85, 95, 85)  # 床
GAME_HEADER_COLOR = QColor(50, 50, 60, 150)  # ゲーム画面の上部の帯（オブジェクトが透けて見えるよう半透明）
TIME_COLOR = QColor(255, 255, 255)  # 残り時間（通常）
TIME_WARNING_COLOR = QColor(255, 70, 70)  # 残り時間（残り5秒以下。AC-006-27）

# プレイヤーの色（AC-001-7。CR-001 でプレイヤー1 = 赤、プレイヤー2 = 青と決めた）
PLAYER_COLORS = {1: QColor(225, 55, 55), 2: QColor(45, 105, 225)}
FINISHED_BADGE_COLOR = QColor(90, 90, 100)  # 勝敗の表示中の「対戦終了」の帯
TURN_FONT_PX = 40  # ターンプレイヤーの表示の文字の高さ（AC-001-7。40px 以上）
TURN_BADGE_PAD_X = 22  # 帯の左右の余白
FRAME_WIDTH = 10  # 外周の枠の太さ（AC-001-7）
PIECE_OUTLINE_WIDTH = 4  # オブジェクトの縁の太さ（AC-001-6）
TIME_FONT_PX = 34
TIME_PULSE_SCALE = 1.45  # 残り5秒以下で、数字が変わった直後の拡大率（AC-006-29）
TIME_PULSE_SECONDS = 0.6  # 拡大から元の大きさに戻るまでの時間（1秒ごとにくり返す）

# 演出（CR-001。DES-018 の Effect を描く）
BANNER_RECT = QRectF(0, 280, config.SCREEN_W, 160)  # 「プレイヤーNのターン！」の帯（AC-001-5）
BANNER_FONT_PX = 84
BANNER_SLIDE = 0.18  # 帯が滑り込む・出ていく時間（演出の長さに対する割合）
EFFECT_TEXT_COLOR = QColor(255, 255, 255)
EFFECT_OUTLINE_COLOR = QColor(20, 20, 30)
SAFE_FONT_PX = 150  # 「セーフ！」（AC-008-12）
COLLAPSE_FONT_PX = 170  # 「崩壊！」（AC-008-13）
COLLAPSE_COLOR = QColor(235, 40, 40)
SHAKE_PX = 18  # 崩壊のときの画面の揺れの大きさ（始め。だんだん小さくする）
SHAKE_HZ = 22.0
CONFETTI_COUNT = 90  # 紙吹雪の枚数（NFR-002 のため控えめにする）

RESULT_SHADE_COLOR = QColor(0, 0, 0, 90)  # 勝敗の表示中にゲーム画面を少し暗くする
RESULT_PANEL_COLOR = QColor(255, 255, 255, 235)
RESULT_PANEL_BORDER_COLOR = QColor(50, 50, 60)
WINNER_COLOR = QColor(200, 120, 0)
LOSER_COLOR = QColor(70, 70, 80)

# 勝敗の表示（仮の配置。requirements.md 4章の画面仕様が空欄のため）
RESULT_PANEL_RECT = QRectF(290, 110, 700, 440)
RESULT_WINNER_RECT = QRectF(290, 135, 700, 80)
RESULT_LOSER_RECT = QRectF(290, 215, 700, 50)
RESULT_MESSAGE_RECT = QRectF(310, 280, 660, 80)
RESULT_WINS_RECT = QRectF(290, 365, 700, 50)
RESULT_BUTTON_Y = 445

GAME_STATES = (GameState.SCROLLING, GameState.AIMING, GameState.SIMULATING, GameState.RESULT)
BOARD_STATES = (GameState.CAMERA, GameState.REVIEW, GameState.SELECT)  # 「今の盤面」を出す画面（T-109）

# 画面の配置（ゲーム画面座標。仮。requirements.md 4章の画面仕様が空欄のため）
HEADER_RECT = QRectF(0, 0, config.SCREEN_W, 72)  # 40px の文字の帯が外周の枠の内側に入る高さ（AC-001-7）
IMAGE_RECT = QRectF(24, 80, 784, 487)  # カメラの映像・撮影画像を縦横比を保って収める枠（T-109 で左に寄せた）
# 「今の盤面」の枠（T-109）。撮影・確認・選択の画面の右側に出す
BOARD_PANEL_RECT = QRectF(828, 80, 428, 487)
BOARD_TITLE_H = 34  # 枠の上の「今の盤面」の帯
BOARD_MARGIN_TOP = 40.0  # タワーのいちばん高い点（なければ土台の上面）の上に空ける余白（ワールド px）
BOARD_MARGIN_BOTTOM = 20.0  # 床の上面の下に映す厚み（ワールド px）
BOARD_MARGIN_SIDE = 60.0  # 土台・オブジェクトの左右の端の外に空ける余白（ワールド px）
BOARD_PANEL_COLOR = QColor(40, 40, 50)
BOARD_TITLE_COLOR = QColor(255, 255, 255)
BOARD_OUTLINE_PX = 2.5  # 盤面の中のオブジェクトの縁の太さ（枠の上での px）
LEFT_CENTER_X = IMAGE_RECT.center().x()  # 左側（映像・サムネイル・ボタン）の中央
MESSAGE_RECT = QRectF(0, 574, config.SCREEN_W, 44)
BUTTON_W, BUTTON_H = 220, 72
BUTTON_Y = 632
ERROR_MESSAGE_RECT = QRectF(140, 220, config.SCREEN_W - 280, 160)

# 選択画面のサムネイルの枠（AC-004-1）。サムネイルは拡大・縮小せず枠の中央に置く（AC-004-5）。
# 枠の大きさは、ゲーム内オブジェクトの長さの上限（SIZE_PARAMS.length_max）が収まるように決める。
THUMBNAIL_CELL = int(config.SIZE_PARAMS.length_max) + 12
THUMBNAIL_GAP = 12
THUMBNAIL_COLUMNS = 4
THUMBNAIL_TOP = 80


@dataclass(frozen=True)
class Button:
    """画面上のボタン。rect はゲーム画面座標。押されたときに GameController の action を args で呼ぶ。"""

    label: str
    rect: QRectF
    action: str
    args: tuple = ()


def _button_at_center(label: str, action: str, center_x: float, y: float = BUTTON_Y) -> Button:
    return Button(label, QRectF(center_x - BUTTON_W / 2, y, BUTTON_W, BUTTON_H), action)


_CENTER_X = config.SCREEN_W / 2
# 撮影・確認・選択の画面のボタンは、右側の盤面（T-109）に重ならないよう左側の中央にそろえる
_BUTTONS = {
    GameState.CAMERA: (_button_at_center("撮影", "shoot", LEFT_CENTER_X),),
    GameState.REVIEW: (
        _button_at_center("撮り直し", "retake", LEFT_CENTER_X - 130),
        _button_at_center("確定", "confirm_shot", LEFT_CENTER_X + 130),
    ),
    GameState.CAMERA_ERROR: (_button_at_center("再試行", "retry_camera", _CENTER_X, 420),),
    GameState.SELECT: (_button_at_center("撮り直し", "retake", LEFT_CENTER_X),),
    GameState.RESULT: (_button_at_center("再対戦", "rematch", _CENTER_X, RESULT_BUTTON_Y),),
}


def buttons_for(view: GameView) -> tuple[Button, ...]:
    """その画面に表示するボタン（サムネイルを除く）。"""
    return _BUTTONS.get(view.state, ())


def thumbnail_cells(count: int) -> list[QRectF]:
    """選択画面のサムネイルの枠（番号順）。1行に THUMBNAIL_COLUMNS 個ずつ、各行を左側（盤面の枠の左。
    T-109）の中央にそろえて並べる。"""
    cells = []
    for index in range(count):
        row, column = divmod(index, THUMBNAIL_COLUMNS)
        in_row = min(THUMBNAIL_COLUMNS, count - row * THUMBNAIL_COLUMNS)
        row_w = in_row * THUMBNAIL_CELL + (in_row - 1) * THUMBNAIL_GAP
        x = LEFT_CENTER_X - row_w / 2 + column * (THUMBNAIL_CELL + THUMBNAIL_GAP)
        y = THUMBNAIL_TOP + row * (THUMBNAIL_CELL + THUMBNAIL_GAP)
        cells.append(QRectF(x, y, THUMBNAIL_CELL, THUMBNAIL_CELL))
    return cells


def board_world_rect(placed_pieces) -> QRectF:
    """「今の盤面」の枠に映すワールド座標の範囲（T-109）。

    横は、土台と積まれたオブジェクト（回転後の頂点）の左右の端の外に BOARD_MARGIN_SIDE を足した範囲。
    縦は、いちばん高い点（なければ土台の上面。土台より低ければ土台の上面）の BOARD_MARGIN_TOP 上から、
    床の上面の BOARD_MARGIN_BOTTOM 下まで。タワーの形が大きく見えるよう、画面の幅全体は映さない。
    """
    physics = config.PHYSICS_CONFIG
    base_x, base_top, base_w, _ = physics.base_rect
    left, right, top = float(base_x), float(base_x + base_w), float(base_top)
    for shape, pose in placed_pieces:
        if len(shape.vertices) == 0:
            continue
        theta = math.radians(pose.angle_deg)  # y が下向きの座標で、正の角度が右回り
        xs, ys = shape.vertices[:, 0], shape.vertices[:, 1]
        rotated_x = xs * math.cos(theta) - ys * math.sin(theta)
        rotated_y = xs * math.sin(theta) + ys * math.cos(theta)
        left = min(left, pose.x + float(rotated_x.min()))
        right = max(right, pose.x + float(rotated_x.max()))
        top = min(top, pose.y + float(rotated_y.min()))
    left -= BOARD_MARGIN_SIDE
    right += BOARD_MARGIN_SIDE
    top -= BOARD_MARGIN_TOP
    bottom = physics.floor_y + BOARD_MARGIN_BOTTOM
    return QRectF(left, top, right - left, bottom - top)


def board_transform(world_rect: QRectF, panel_rect: QRectF) -> tuple[float, tuple[float, float]]:
    """world_rect を panel_rect に縦横同じ倍率で収める (倍率, (平行移動 x, y))（T-109）。

    枠に収まる最大の倍率にし、左右は中央、上下は床が見えるよう枠の下端にそろえる。
    ゲーム画面座標 = ワールド座標 × 倍率 + 平行移動。
    """
    scale = min(panel_rect.width() / world_rect.width(), panel_rect.height() / world_rect.height())
    left = panel_rect.x() + (panel_rect.width() - world_rect.width() * scale) / 2
    top = panel_rect.bottom() - world_rect.height() * scale
    return scale, (left - world_rect.x() * scale, top - world_rect.y() * scale)


def _thumbnail_buttons(view: GameView) -> list[Button]:
    """選択画面のサムネイルを、select_candidate(番号) を呼ぶボタンとして返す（AC-004-2）。"""
    if view.state != GameState.SELECT:
        return []
    return [Button("", rect, "select_candidate", (index,))
            for index, rect in enumerate(thumbnail_cells(len(view.thumbnails)))]


def button_at(view: GameView, gx: float, gy: float) -> Button | None:
    """ゲーム画面座標 (gx, gy) にあるボタン（サムネイルを含む）。なければ None。"""
    for button in (*buttons_for(view), *_thumbnail_buttons(view)):
        if button.rect.contains(gx, gy):
            return button
    return None


def bgr_to_qimage(image: np.ndarray) -> QImage:
    """BGR（または BGRA）の uint8 画像を QImage に変換する。元の配列とメモリを共有しない。"""
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    if image.ndim == 3 and image.shape[2] == 4:
        qimage = QImage(image.data, width, height, image.strides[0], QImage.Format_ARGB32)
    else:
        qimage = QImage(image.data, width, height, image.strides[0], QImage.Format_BGR888)
    return qimage.copy()


def fit_rect(image_w: int, image_h: int, area: QRectF) -> QRectF:
    """縦横比を保って area に収まる最大の長方形（area の中央に置く）。"""
    scale = min(area.width() / image_w, area.height() / image_h)
    w, h = image_w * scale, image_h * scale
    return QRectF(area.x() + (area.width() - w) / 2, area.y() + (area.height() - h) / 2, w, h)


def _font(pixel_size: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setPixelSize(pixel_size)
    font.setBold(bold)
    return font


def player_color(player: int) -> QColor:
    """プレイヤーの色（AC-001-7）。"""
    return PLAYER_COLORS.get(player, FINISHED_BADGE_COLOR)


class Renderer:
    """GameView を描く。"""

    def __init__(self) -> None:
        # 残り時間の数字が最後に変わった時刻（AC-006-29 の拡大・縮小に使う）
        self._last_seconds: int | None = None
        self._seconds_changed_at = 0.0
        self._now = 0.0
        self._effects: dict[str, Effect] = {}
        # 紙吹雪の1枚ずつの動き（毎回同じになるよう、決まった種から作る）
        rng = random.Random(7)
        self._confetti = [
            (rng.random(), rng.random(), rng.uniform(8, 16), rng.uniform(5, 9), rng.random() * 2 * math.pi,
             rng.uniform(0.6, 1.4), rng.choice((0, 1, 2)))
            for _ in range(CONFETTI_COUNT)
        ]

    def draw(self, painter: QPainter, view: GameView | None, transform: LetterboxTransform,
             now: float | None = None, effects: list[Effect] | tuple = ()) -> None:
        """ウィンドウ全体を黒く塗り、ゲーム画面を transform に従って描く（NFR-004-2）。

        painter はウィンドウ座標のもの。この関数の中でゲーム画面座標に切り替える。
        now は秒（単調増加）。省略すると time.monotonic() を使う（残り時間の拡大・縮小に使う）。
        effects は EffectTracker.active(now) の結果（DES-018）。
        """
        self._now = time.monotonic() if now is None else now
        self._effects = {effect.kind: effect for effect in effects}
        window = painter.window()
        painter.fillRect(window, BAR_COLOR)
        painter.save()
        try:
            ox, oy = transform.offset
            painter.translate(ox, oy)
            painter.scale(transform.scale, transform.scale)
            # ここから先はゲーム画面座標（1280×720）
            game_rect = QRectF(0, 0, config.SCREEN_W, config.SCREEN_H)
            painter.setClipRect(game_rect)
            painter.fillRect(game_rect, GAME_BACKGROUND_COLOR)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            if view is not None:
                collapse = self._effects.get(COLLAPSE)
                if collapse is not None:
                    # 崩壊の揺れ（AC-008-13）。表示範囲（view_top_y）は変えず、描く位置だけをずらす
                    amplitude = SHAKE_PX * (1.0 - collapse.progress)
                    phase = collapse.progress * SHAKE_HZ * 2 * math.pi
                    painter.translate(amplitude * math.sin(phase), amplitude * 0.6 * math.cos(phase * 1.3))
                self._draw_game(painter, view)
                self._draw_effects(painter)
        finally:
            painter.restore()

    # --- 画面ごとの描画（ゲーム画面座標） ---

    def _draw_game(self, painter: QPainter, view: GameView) -> None:
        if view.state == GameState.CAMERA:
            self._draw_image(painter, view.preview_frame)
        elif view.state == GameState.REVIEW:
            self._draw_image(painter, view.shot_image)
        elif view.state == GameState.CAMERA_ERROR:
            self._draw_error(painter, view.message)
        elif view.state == GameState.SELECT:
            self._draw_thumbnails(painter, view.thumbnails)
        if view.state in BOARD_STATES:
            self._draw_board(painter, view)
        elif view.state in GAME_STATES:
            self._draw_world(painter, view)
            # 「崩壊！」の間は勝敗を描かない（AC-008-13）
            if view.state == GameState.RESULT and COLLAPSE not in self._effects:
                self._draw_result(painter, view)
        if view.state != GameState.CAMERA_ERROR:
            self._draw_message(painter, view.message)
        if not (view.state == GameState.RESULT and COLLAPSE in self._effects):
            for button in buttons_for(view):
                self._draw_button(painter, button)
        self._draw_header(painter, view)
        self._draw_turn_frame(painter, view)

    def _draw_header(self, painter: QPainter, view: GameView) -> None:
        """ターンプレイヤーと両者の勝利数（AC-001-3, AC-001-7, AC-009-3）。ゲーム画面では残り時間も（AC-006-13）。"""
        in_game = view.state in GAME_STATES
        painter.fillRect(HEADER_RECT, GAME_HEADER_COLOR if in_game else HEADER_COLOR)
        self._draw_turn_badge(painter, view)
        painter.setPen(HEADER_TEXT_COLOR)
        painter.setFont(_font(24))
        wins_1, wins_2 = view.wins
        text_rect = HEADER_RECT.adjusted(24, FRAME_WIDTH / 2, -24 - FRAME_WIDTH, 0)
        painter.drawText(text_rect, Qt.AlignRight | Qt.AlignVCenter,
                         f"勝利数  プレイヤー1: {wins_1}   プレイヤー2: {wins_2}")
        if in_game and view.remaining_seconds is not None:
            self._draw_remaining(painter, view)

    def _draw_turn_badge(self, painter: QPainter, view: GameView) -> None:
        """「プレイヤーNのターン」を、ターンプレイヤーの色の帯の上に 40px の文字で描く（AC-001-3, AC-001-7）。

        勝敗の表示中は対戦が終わっているので、灰色の帯に「対戦終了」と出す。
        """
        if view.state == GameState.RESULT:
            text, color = "対戦終了", FINISHED_BADGE_COLOR
        else:
            text, color = f"プレイヤー{view.turn_player}のターン", player_color(view.turn_player)
        font = _font(TURN_FONT_PX, bold=True)
        text_w = QFontMetricsF(font).horizontalAdvance(text)
        # 外周の枠（FRAME_WIDTH）の内側に置く
        badge = QRectF(FRAME_WIDTH + 8, FRAME_WIDTH + 4, text_w + 2 * TURN_BADGE_PAD_X,
                       HEADER_RECT.height() - FRAME_WIDTH - 10)
        painter.setPen(QPen(HEADER_TEXT_COLOR, 2))
        painter.setBrush(color)
        painter.drawRoundedRect(badge, 12, 12)
        painter.setBrush(Qt.NoBrush)
        painter.setFont(font)
        painter.drawText(badge, Qt.AlignCenter, text)

    def _draw_remaining(self, painter: QPainter, view: GameView) -> None:
        """残り時間（AC-006-13）。5秒以下は赤（AC-006-27）にし、数字が変わるたびに大きくしてから
        元の大きさに戻す（AC-006-29）。"""
        if view.remaining_seconds != self._last_seconds:
            self._last_seconds = view.remaining_seconds
            self._seconds_changed_at = self._now
        scale = 1.0
        if view.time_warning:
            elapsed = self._now - self._seconds_changed_at
            t = min(max(elapsed / TIME_PULSE_SECONDS, 0.0), 1.0)
            scale = 1.0 + (TIME_PULSE_SCALE - 1.0) * (1.0 - t) ** 2
        painter.save()
        try:
            center = HEADER_RECT.center() + QPointF(0, FRAME_WIDTH / 2)
            painter.translate(center)
            painter.scale(scale, scale)
            painter.setPen(TIME_WARNING_COLOR if view.time_warning else TIME_COLOR)
            painter.setFont(_font(TIME_FONT_PX, bold=True))
            box = QRectF(-200, -HEADER_RECT.height() / 2, 400, HEADER_RECT.height())
            painter.drawText(box, Qt.AlignCenter, f"残り {view.remaining_seconds} 秒")
        finally:
            painter.restore()

    def _draw_turn_frame(self, painter: QPainter, view: GameView) -> None:
        """対戦中（勝敗の表示中を除く）、ゲーム画面の外周をターンプレイヤーの色の枠で囲む（AC-001-7）。"""
        if view.state == GameState.RESULT:
            return
        half = FRAME_WIDTH / 2
        painter.setPen(QPen(player_color(view.turn_player), FRAME_WIDTH))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(half, half, config.SCREEN_W - FRAME_WIDTH, config.SCREEN_H - FRAME_WIDTH))

    # --- ゲーム画面 ---

    def _draw_world(self, painter: QPainter, view: GameView) -> None:
        """土台・床・積まれたオブジェクト・落下前のオブジェクト（AC-005-1, AC-008-5, AC-008-11）。"""
        painter.fillRect(QRectF(0, 0, config.SCREEN_W, config.SCREEN_H), SKY_COLOR)
        top = view.view_top_y
        physics = config.PHYSICS_CONFIG
        # 床: 上面 floor_y から画面の下端まで、画面の幅全体（AC-008-5、D-07）
        floor_screen_y = physics.floor_y - top
        if floor_screen_y < config.SCREEN_H:
            painter.fillRect(QRectF(0, floor_screen_y, config.SCREEN_W, config.SCREEN_H - floor_screen_y),
                             FLOOR_COLOR)
        # 土台（AC-008-11）
        bx, by, bw, bh = physics.base_rect
        painter.setPen(QPen(BASE_EDGE_COLOR, 2))
        painter.setBrush(BASE_COLOR)
        painter.drawRect(QRectF(bx, by - top, bw, bh))
        painter.setBrush(Qt.NoBrush)
        # 縁は落としたプレイヤーの色（AC-001-6）。数が合わないときは縁を描かない
        players = view.placed_players if len(view.placed_players) == len(view.placed_pieces) else []
        for index, (shape, pose) in enumerate(view.placed_pieces):
            self._draw_piece(painter, shape, pose, top, players[index] if players else None)
        if view.held_piece is not None:
            shape, pose = view.held_piece
            self._draw_piece(painter, shape, pose, top, view.turn_player)

    def _draw_result(self, painter: QPainter, view: GameView) -> None:
        """勝者・敗者、崩壊の理由（result_message）、両者の勝利数（AC-008-3, AC-008-10, AC-009-3）。

        ゲーム画面（T-080）の上に重ねる。「再対戦」ボタンは buttons_for で描く。
        """
        painter.fillRect(QRectF(0, 0, config.SCREEN_W, config.SCREEN_H), RESULT_SHADE_COLOR)
        confetti = self._effects.get(CONFETTI)
        if confetti is not None:
            self._draw_confetti(painter, confetti)
        painter.setPen(QPen(RESULT_PANEL_BORDER_COLOR, 3))
        painter.setBrush(RESULT_PANEL_COLOR)
        painter.drawRoundedRect(RESULT_PANEL_RECT, 16, 16)
        painter.setBrush(Qt.NoBrush)
        if view.winner in (1, 2):
            loser = 3 - view.winner
            painter.setPen(WINNER_COLOR)
            painter.setFont(_font(56, bold=True))
            painter.drawText(RESULT_WINNER_RECT, Qt.AlignCenter, f"プレイヤー{view.winner}の勝ち！")
            painter.setPen(LOSER_COLOR)
            painter.setFont(_font(30, bold=True))
            painter.drawText(RESULT_LOSER_RECT, Qt.AlignCenter, f"プレイヤー{loser}の負け")
        if view.result_message:
            painter.setPen(MESSAGE_COLOR)
            painter.setFont(_font(28, bold=True))
            painter.drawText(RESULT_MESSAGE_RECT, Qt.AlignCenter | Qt.TextWordWrap, view.result_message)
        wins_1, wins_2 = view.wins
        painter.setPen(TEXT_COLOR)
        painter.setFont(_font(30))
        painter.drawText(RESULT_WINS_RECT, Qt.AlignCenter,
                         f"勝利数   プレイヤー1: {wins_1}   プレイヤー2: {wins_2}")

    def _draw_board(self, painter: QPainter, view: GameView) -> None:
        """右側の枠に、積まれたオブジェクト・土台・床を縮小して描く（T-109）。

        オブジェクトの縁は落としたプレイヤーの色（AC-001-6 と同じ）。
        """
        panel = BOARD_PANEL_RECT
        painter.save()
        try:
            painter.setPen(Qt.NoPen)
            painter.setBrush(BOARD_PANEL_COLOR)
            painter.drawRoundedRect(panel, 10, 10)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(BOARD_TITLE_COLOR)
            painter.setFont(_font(22, bold=True))
            painter.drawText(QRectF(panel.x(), panel.y(), panel.width(), BOARD_TITLE_H), Qt.AlignCenter, "今の盤面")
            area = panel.adjusted(6, BOARD_TITLE_H, -6, -6)
            painter.setClipRect(area, Qt.IntersectClip)
            painter.fillRect(area, SKY_COLOR)
            world = board_world_rect(view.placed_pieces)
            scale, (ox, oy) = board_transform(world, area)
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            physics = config.PHYSICS_CONFIG
            # 床は枠の左右いっぱいに描く（映す範囲より横に広い場合も切れないように）
            painter.fillRect(QRectF(world.x() - area.width() / scale, physics.floor_y, world.width() + 2 * area.width() / scale,
                                    world.bottom() - physics.floor_y + area.height() / scale), FLOOR_COLOR)
            bx, by, bw, bh = physics.base_rect
            painter.setPen(QPen(BASE_EDGE_COLOR, 2 / scale))
            painter.setBrush(BASE_COLOR)
            painter.drawRect(QRectF(bx, by, bw, bh))
            painter.setBrush(Qt.NoBrush)
            players = view.placed_players if len(view.placed_players) == len(view.placed_pieces) else []
            for index, (shape, pose) in enumerate(view.placed_pieces):
                self._draw_piece(painter, shape, pose, 0.0, players[index] if players else None,
                                 outline_width=BOARD_OUTLINE_PX / scale)
        finally:
            painter.restore()

    def _draw_piece(self, painter: QPainter, shape: PieceShape, pose: Pose, view_top_y: float,
                    player: int | None = None, outline_width: float = PIECE_OUTLINE_WIDTH) -> None:
        """切り抜き画像を、重心がワールド座標 (pose.x, pose.y) に来るよう置き、重心のまわりに回して描く（D-10）。

        player があれば、輪郭（vertices。重心が原点）をそのプレイヤーの色で縁取る（AC-001-6）。
        """
        qimage = bgr_to_qimage(shape.cutout)
        cx, cy = shape.centroid_in_cutout
        painter.save()
        try:
            painter.translate(pose.x, pose.y - view_top_y)
            painter.rotate(pose.angle_deg)  # y が下向きの座標なので、正の角度で右回り
            painter.drawImage(QPointF(-cx, -cy), qimage)
            if player is not None and len(shape.vertices) >= 3:
                outline = QPolygonF([QPointF(float(x), float(y)) for x, y in shape.vertices])
                pen = QPen(player_color(player), outline_width)
                pen.setJoinStyle(Qt.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawPolygon(outline)
        finally:
            painter.restore()

    def _draw_image(self, painter: QPainter, image: np.ndarray | None) -> None:
        """カメラの映像（AC-002-1）または撮影画像（AC-002-2）を、縦横比を保って枠に収める。"""
        painter.fillRect(IMAGE_RECT, IMAGE_BACKGROUND_COLOR)
        if image is None:
            return
        qimage = bgr_to_qimage(image)
        if qimage.width() == 0 or qimage.height() == 0:
            return
        painter.drawImage(fit_rect(qimage.width(), qimage.height(), IMAGE_RECT), qimage)

    def _draw_thumbnails(self, painter: QPainter, thumbnails: list[np.ndarray]) -> None:
        """切り抜き画像を、拡大・縮小せず（ゲーム画面の表示倍率のみ）枠の中央に描く（AC-004-1, AC-004-5）。"""
        for thumbnail, cell in zip(thumbnails, thumbnail_cells(len(thumbnails))):
            painter.setPen(QPen(THUMBNAIL_BORDER_COLOR, 2))
            painter.setBrush(THUMBNAIL_CELL_COLOR)
            painter.drawRoundedRect(cell, 8, 8)
            painter.setBrush(Qt.NoBrush)
            qimage = bgr_to_qimage(thumbnail)
            x = cell.center().x() - qimage.width() / 2
            y = cell.center().y() - qimage.height() / 2
            painter.drawImage(QRectF(x, y, qimage.width(), qimage.height()), qimage)

    def _draw_message(self, painter: QPainter, message: str | None) -> None:
        """「物体が見つかりません」などのメッセージ（AC-003-3）。"""
        if not message:
            return
        painter.setPen(MESSAGE_COLOR)
        painter.setFont(_font(26, bold=True))
        painter.drawText(MESSAGE_RECT, Qt.AlignCenter, message)

    def _draw_error(self, painter: QPainter, message: str | None) -> None:
        """カメラを起動できないときのメッセージ（AC-002-4）。"""
        painter.setPen(MESSAGE_COLOR)
        painter.setFont(_font(32, bold=True))
        painter.drawText(ERROR_MESSAGE_RECT, Qt.AlignCenter | Qt.TextWordWrap, message or "")

    def _draw_button(self, painter: QPainter, button: Button) -> None:
        painter.setPen(Qt.NoPen)
        painter.setBrush(BUTTON_COLOR)
        painter.drawRoundedRect(button.rect, 12, 12)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(BUTTON_TEXT_COLOR))
        painter.setFont(_font(30, bold=True))
        painter.drawText(button.rect, Qt.AlignCenter, button.label)

    # --- 演出（CR-001、DES-018） ---

    def _draw_effects(self, painter: QPainter) -> None:
        """画面の中央に出す大きな文字の演出（AC-001-5, AC-008-12, AC-008-13）。"""
        for kind in (FIRST_PLAYER, TURN):
            effect = self._effects.get(kind)
            if effect is not None:
                text = (f"先攻はプレイヤー{effect.player}！" if kind == FIRST_PLAYER
                        else f"プレイヤー{effect.player}のターン！")
                self._draw_banner(painter, text, player_color(effect.player), effect.progress)
        safe = self._effects.get(SAFE)
        if safe is not None:
            self._draw_pop_text(painter, "セーフ！", player_color(safe.player), SAFE_FONT_PX, safe.progress)
        collapse = self._effects.get(COLLAPSE)
        if collapse is not None:
            self._draw_pop_text(painter, "崩壊！", COLLAPSE_COLOR, COLLAPSE_FONT_PX, collapse.progress)

    def _draw_banner(self, painter: QPainter, text: str, color: QColor, progress: float) -> None:
        """プレイヤーの色の帯を左から滑り込ませ、少し止めて右へ出す（AC-001-5）。"""
        if progress < BANNER_SLIDE:
            t = progress / BANNER_SLIDE
            x = -config.SCREEN_W * (1.0 - t) ** 3  # 速く入って、ゆっくり止まる
        elif progress > 1.0 - BANNER_SLIDE:
            t = (progress - (1.0 - BANNER_SLIDE)) / BANNER_SLIDE
            x = config.SCREEN_W * t ** 3
        else:
            x = 0.0
        painter.save()
        try:
            painter.fillRect(QRectF(0, 0, config.SCREEN_W, config.SCREEN_H), QColor(0, 0, 0, 70))
            painter.translate(x, 0)
            band = QColor(color)
            band.setAlpha(235)
            painter.fillRect(BANNER_RECT, band)
            painter.fillRect(QRectF(BANNER_RECT.left(), BANNER_RECT.top() - 8, BANNER_RECT.width(), 6),
                             EFFECT_TEXT_COLOR)
            painter.fillRect(QRectF(BANNER_RECT.left(), BANNER_RECT.bottom() + 2, BANNER_RECT.width(), 6),
                             EFFECT_TEXT_COLOR)
            self._draw_outlined_text(painter, BANNER_RECT, text, _font(BANNER_FONT_PX, bold=True),
                                     EFFECT_TEXT_COLOR)
        finally:
            painter.restore()

    def _draw_pop_text(self, painter: QPainter, text: str, color: QColor, font_px: int, progress: float) -> None:
        """文字をはずむように大きくしてから少し戻し、最後に薄くして消す（AC-008-12, AC-008-13）。"""
        if progress < 0.25:
            t = progress / 0.25
            scale = 0.3 + 0.95 * math.sin(t * math.pi / 2)  # 0.3 → 1.25
        elif progress < 0.4:
            t = (progress - 0.25) / 0.15
            scale = 1.25 - 0.25 * t  # 1.25 → 1.0
        else:
            scale = 1.0
        opacity = 1.0 if progress < 0.8 else max(0.0, (1.0 - progress) / 0.2)
        painter.save()
        try:
            painter.setOpacity(opacity)
            painter.translate(config.SCREEN_W / 2, config.SCREEN_H / 2)
            painter.scale(scale, scale)
            box = QRectF(-config.SCREEN_W / 2, -font_px, config.SCREEN_W, 2 * font_px)
            self._draw_outlined_text(painter, box, text, _font(font_px, bold=True), color)
        finally:
            painter.restore()

    @staticmethod
    def _draw_outlined_text(painter: QPainter, rect: QRectF, text: str, font: QFont, color: QColor) -> None:
        """太い縁取りのついた文字（背景の色によらず読めるように）。"""
        metrics = QFontMetricsF(font)
        width = metrics.horizontalAdvance(text)
        x = rect.center().x() - width / 2
        y = rect.center().y() + (metrics.ascent() - metrics.descent()) / 2
        path = QPainterPath()
        path.addText(QPointF(x, y), font, text)
        pen = QPen(EFFECT_OUTLINE_COLOR, max(4.0, font.pixelSize() / 10))
        pen.setJoinStyle(Qt.RoundJoin)
        painter.strokePath(path, pen)
        painter.fillPath(path, color)

    def _draw_confetti(self, painter: QPainter, effect: Effect) -> None:
        """勝者の色（明るさを3段階に変える）の紙吹雪を、上から降らせる（AC-009-7）。"""
        base = player_color(effect.player)
        shades = (base, base.lighter(150), base.darker(140))
        height = config.SCREEN_H + 40
        painter.save()
        try:
            painter.setPen(Qt.NoPen)
            for x0, phase, w, h, spin, speed, shade in self._confetti:
                fall = (effect.progress * speed + phase) % 1.0
                y = fall * height - 20
                x = x0 * config.SCREEN_W + 30 * math.sin(2 * math.pi * (fall * 2 + phase))
                angle = math.degrees(spin + fall * 4 * math.pi * speed)
                painter.save()
                painter.translate(x, y)
                painter.rotate(angle)
                painter.setBrush(shades[shade])
                painter.drawRect(QRectF(-w / 2, -h / 2, w, h))
                painter.restore()
        finally:
            painter.restore()
