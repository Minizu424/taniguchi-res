"""メインウィンドウ（DES-016）。

T-077 では、ウィンドウの骨組みを実装する。
- QTimer で約60回/秒 controller.tick(dt) を呼ぶ（NFR-002）。
- ウィンドウの大きさの変更・全画面表示で、ゲーム画面（1280×720）を縦横同じ倍率で
  ウィンドウに収まる最大の大きさに表示し、余りを黒く塗る（NFR-004-2）。
各画面の描画（Renderer）と入力の中継は T-078 以降で追加する。

対応REQ: NFR-004（NFR-004-1, NFR-004-2）、NFR-002
"""

from PyQt5.QtCore import QElapsedTimer, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QMainWindow, QWidget

from src.game import config
from src.ui.coords import LetterboxTransform

TICK_INTERVAL_MS = 16  # 約60回/秒
BAR_COLOR = QColor(0, 0, 0)  # 余りの黒い帯（NFR-004-2）
GAME_BACKGROUND_COLOR = QColor(235, 235, 235)  # ゲーム画面の背景
GAME_FRAME_COLOR = QColor(120, 120, 120)  # ゲーム画面の枠


class GameCanvas(QWidget):
    """ゲーム画面を、ウィンドウの大きさに合わせて縦横同じ倍率で描くウィジェット。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    def transform(self) -> LetterboxTransform | None:
        """現在のウィジェットの大きさ（Qt の論理ピクセル）に対する座標の換算。大きさが0なら None。"""
        if self.width() <= 0 or self.height() <= 0:
            return None
        return LetterboxTransform(self.width(), self.height(), config.SCREEN_W, config.SCREEN_H)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), BAR_COLOR)
            transform = self.transform()
            if transform is None:
                return
            ox, oy = transform.offset
            painter.translate(ox, oy)
            painter.scale(transform.scale, transform.scale)
            # ここから先はゲーム画面座標（1280×720）で描く
            self.paint_game(painter)
        finally:
            painter.end()

    def paint_game(self, painter: QPainter) -> None:
        """ゲーム画面座標で描画する。T-077 では背景と枠だけを描く。"""
        game_rect = QRectF(0, 0, config.SCREEN_W, config.SCREEN_H)
        painter.fillRect(game_rect, GAME_BACKGROUND_COLOR)
        pen = QPen(GAME_FRAME_COLOR)
        pen.setWidthF(0)  # 拡大率によらず1ピクセルの線
        painter.setPen(pen)
        painter.drawRect(game_rect)


class MainWindow(QMainWindow):
    """アプリのウィンドウ。毎フレーム controller.tick(dt) を呼び、ゲーム画面を描画する。

    controller は DES-014 の GameController（tick(dt) と view() を持つもの）。
    """

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._canvas = GameCanvas(self)
        self.setCentralWidget(self._canvas)
        self.resize(config.SCREEN_W, config.SCREEN_H)

        self._clock = QElapsedTimer()
        self._clock.start()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(TICK_INTERVAL_MS)

    def _on_tick(self) -> None:
        """前回からの経過時間（秒）で controller.tick を呼び、再描画を依頼する。"""
        dt = self._clock.restart() / 1000.0
        self._controller.tick(dt)
        self._canvas.update()

    def keyPressEvent(self, event) -> None:
        # 全画面表示の切り替え（NFR-004-2 の全画面表示を行うため。キーの割り当ては要確認）
        if event.key() == Qt.Key_F11 and not event.isAutoRepeat():
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        super().keyPressEvent(event)
