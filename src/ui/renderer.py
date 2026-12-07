"""各画面の描画（DES-016）。

T-078 では、撮影（CAMERA）・撮影画像の確認（REVIEW）・カメラ起動失敗（CAMERA_ERROR）の画面と、
すべての画面に出すターンプレイヤー・勝利数の表示を描く。T-079 で選択（SELECT）の画面を追加した。
ゲーム・勝敗の画面は T-080 以降で追加する。

ボタンはゲーム画面座標の長方形として描き、クリックの判定（button_at）もゲーム画面座標で行う。
ボタンが押されたときに呼ぶ GameController のメソッド名を Button.action に、引数を Button.args に持つ。
選択画面のサムネイルも、select_candidate(番号) を呼ぶボタンとして扱う。
Renderer はゲームのルール（判定・状態遷移）を持たず、GameView を描くだけである。

対応REQ: REQ-001（AC-001-3）、REQ-002（AC-002-1〜AC-002-4, AC-002-7）、REQ-003（AC-003-1, AC-003-3）、
REQ-004（AC-004-1〜AC-004-5）、
REQ-009（AC-009-3）、NFR-004（NFR-004-2）
"""

from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen

from src.game import config
from src.game.controller import GameState, GameView
from src.ui.coords import LetterboxTransform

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

# 画面の配置（ゲーム画面座標。仮。requirements.md 4章の画面仕様が空欄のため）
HEADER_RECT = QRectF(0, 0, config.SCREEN_W, 56)
IMAGE_RECT = QRectF(200, 72, 880, 495)  # カメラの映像・撮影画像を縦横比を保って収める枠
MESSAGE_RECT = QRectF(0, 574, config.SCREEN_W, 44)
BUTTON_W, BUTTON_H = 220, 72
BUTTON_Y = 632
ERROR_MESSAGE_RECT = QRectF(140, 220, config.SCREEN_W - 280, 160)

# 選択画面のサムネイルの枠（AC-004-1）。サムネイルは拡大・縮小せず枠の中央に置く（AC-004-5）。
# 枠の大きさは、ゲーム内オブジェクトの長さの上限（SIZE_PARAMS.length_max）が収まるように決める。
THUMBNAIL_CELL = int(config.SIZE_PARAMS.length_max) + 12
THUMBNAIL_GAP = 12
THUMBNAIL_COLUMNS = 4
THUMBNAIL_TOP = 72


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
_BUTTONS = {
    GameState.CAMERA: (_button_at_center("撮影", "shoot", _CENTER_X),),
    GameState.REVIEW: (
        _button_at_center("撮り直し", "retake", _CENTER_X - 160),
        _button_at_center("確定", "confirm_shot", _CENTER_X + 160),
    ),
    GameState.CAMERA_ERROR: (_button_at_center("再試行", "retry_camera", _CENTER_X, 420),),
    GameState.SELECT: (_button_at_center("撮り直し", "retake", _CENTER_X),),
}


def buttons_for(view: GameView) -> tuple[Button, ...]:
    """その画面に表示するボタン（サムネイルを除く）。"""
    return _BUTTONS.get(view.state, ())


def thumbnail_cells(count: int) -> list[QRectF]:
    """選択画面のサムネイルの枠（番号順）。1行に THUMBNAIL_COLUMNS 個ずつ、各行を中央にそろえて並べる。"""
    cells = []
    for index in range(count):
        row, column = divmod(index, THUMBNAIL_COLUMNS)
        in_row = min(THUMBNAIL_COLUMNS, count - row * THUMBNAIL_COLUMNS)
        row_w = in_row * THUMBNAIL_CELL + (in_row - 1) * THUMBNAIL_GAP
        x = (config.SCREEN_W - row_w) / 2 + column * (THUMBNAIL_CELL + THUMBNAIL_GAP)
        y = THUMBNAIL_TOP + row * (THUMBNAIL_CELL + THUMBNAIL_GAP)
        cells.append(QRectF(x, y, THUMBNAIL_CELL, THUMBNAIL_CELL))
    return cells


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


class Renderer:
    """GameView を描く。"""

    def draw(self, painter: QPainter, view: GameView | None, transform: LetterboxTransform) -> None:
        """ウィンドウ全体を黒く塗り、ゲーム画面を transform に従って描く（NFR-004-2）。

        painter はウィンドウ座標のもの。この関数の中でゲーム画面座標に切り替える。
        """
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
                self._draw_game(painter, view)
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
        if view.state != GameState.CAMERA_ERROR:
            self._draw_message(painter, view.message)
        for button in buttons_for(view):
            self._draw_button(painter, button)
        self._draw_header(painter, view)

    def _draw_header(self, painter: QPainter, view: GameView) -> None:
        """ターンプレイヤーと両者の勝利数（AC-001-3, AC-009-3）。"""
        painter.fillRect(HEADER_RECT, HEADER_COLOR)
        painter.setPen(HEADER_TEXT_COLOR)
        painter.setFont(_font(28, bold=True))
        text_rect = HEADER_RECT.adjusted(24, 0, -24, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter,
                         f"プレイヤー{view.turn_player}のターン")
        painter.setFont(_font(24))
        wins_1, wins_2 = view.wins
        painter.drawText(text_rect, Qt.AlignRight | Qt.AlignVCenter,
                         f"勝利数  プレイヤー1: {wins_1}   プレイヤー2: {wins_2}")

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
