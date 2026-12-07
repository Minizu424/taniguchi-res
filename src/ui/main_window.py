"""メインウィンドウ（DES-016）。

T-077 では、ウィンドウの骨組みを実装する。
- QTimer で約60回/秒 controller.tick(dt) を呼ぶ（NFR-002）。
- ウィンドウの大きさの変更・全画面表示で、ゲーム画面（1280×720）を縦横同じ倍率で
  ウィンドウに収まる最大の大きさに表示し、余りを黒く塗る（NFR-004-2）。
T-078 では、各画面の描画を Renderer に任せ、ボタンのクリックを controller の対応する
メソッドに中継する。T-079 で選択画面のサムネイルのクリック（select_candidate）を追加した。落下前の操作（マウス・キー・ホイール）の中継は T-081 で追加する。

対応REQ: NFR-004（NFR-004-1, NFR-004-2）、NFR-002、REQ-002（AC-002-2, AC-002-3, AC-002-7）、
REQ-004（AC-004-2, AC-004-4）
"""

from PyQt5.QtCore import QElapsedTimer, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPainter
from PyQt5.QtWidgets import QMainWindow, QWidget

from src.game import config
from src.ui.coords import LetterboxTransform
from src.ui.renderer import Renderer, button_at

TICK_INTERVAL_MS = 16  # 約60回/秒


class GameCanvas(QWidget):
    """ゲーム画面を、ウィンドウの大きさに合わせて縦横同じ倍率で描くウィジェット。

    view_provider は描画する GameView を返す関数（controller.view）。
    左クリックの位置はゲーム画面座標に換算して clicked で通知する。
    """

    clicked = pyqtSignal(float, float)  # ゲーム画面座標

    def __init__(self, view_provider, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self._view_provider = view_provider
        self._renderer = Renderer()

    def transform(self) -> LetterboxTransform | None:
        """現在のウィジェットの大きさ（Qt の論理ピクセル）に対する座標の換算。大きさが0なら None。"""
        if self.width() <= 0 or self.height() <= 0:
            return None
        return LetterboxTransform(self.width(), self.height(), config.SCREEN_W, config.SCREEN_H)

    def paintEvent(self, event) -> None:
        transform = self.transform()
        if transform is None:
            return
        painter = QPainter(self)
        try:
            self._renderer.draw(painter, self._view_provider(), transform)
        finally:
            painter.end()

    def mousePressEvent(self, event) -> None:
        transform = self.transform()
        if event.button() == Qt.LeftButton and transform is not None:
            self.clicked.emit(*transform.to_game(event.x(), event.y()))
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    """アプリのウィンドウ。毎フレーム controller.tick(dt) を呼び、ゲーム画面を描画する。

    controller は DES-014 の GameController（tick(dt) と view() を持つもの）。
    """

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._canvas = GameCanvas(controller.view, self)
        self._canvas.clicked.connect(self._on_click)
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

    def _on_click(self, gx: float, gy: float) -> None:
        """ボタン・サムネイルの上のクリックなら、対応する controller のメソッドを呼ぶ
        （撮影・撮り直し・確定・再試行・候補の選択）。"""
        button = button_at(self._controller.view(), gx, gy)
        if button is not None:
            getattr(self._controller, button.action)(*button.args)

    def keyPressEvent(self, event) -> None:
        # 全画面表示の切り替え（NFR-004-2 の全画面表示を行うため。キーの割り当ては要確認）
        if event.key() == Qt.Key_F11 and not event.isAutoRepeat():
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        super().keyPressEvent(event)
