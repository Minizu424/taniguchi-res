"""メインウィンドウ（DES-016）。

T-077 では、ウィンドウの骨組みを実装する。
- QTimer で約60回/秒 controller.tick(dt) を呼ぶ（NFR-002）。
- ウィンドウの大きさの変更・全画面表示で、ゲーム画面（1280×720）を縦横同じ倍率で
  ウィンドウに収まる最大の大きさに表示し、余りを黒く塗る（NFR-004-2）。
T-078 では、各画面の描画を Renderer に任せ、ボタンのクリックを controller の対応する
メソッドに中継する。T-079 で選択画面のサムネイルのクリック（select_candidate）を追加した。
T-081 で落下前の操作（マウスのドラッグ・キー・ホイール）の中継を、T-082 で勝敗画面の
「再対戦」ボタン（rematch）を追加した（ボタンの定義は renderer.py）。
T-096（CR-001）で、毎フレーム tick の後に EffectTracker.update を呼んで演出を描き、
blocks_input が True の間はボタン・サムネイルのクリックを controller に渡さないようにした
（AC-001-5, AC-008-12, AC-008-13。キー・ドラッグ・ホイールは止めない。DES-018）。

入力は状態によらず controller に渡す。状態に合わない操作を無視するのは controller の役目である
（DES-014。例: SCROLLING 中の操作、AC-006-28）。

対応REQ: NFR-004（NFR-004-1〜NFR-004-3）、NFR-002、REQ-002（AC-002-2, AC-002-3, AC-002-7）、
REQ-004（AC-004-2, AC-004-4）、REQ-009（AC-009-1）、REQ-006（AC-006-1, AC-006-5, AC-006-6, AC-006-11, AC-006-12,
AC-006-17〜AC-006-22, AC-006-26）
"""

from PyQt5.QtCore import QElapsedTimer, QEvent, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPainter
from PyQt5.QtWidgets import QMainWindow, QWidget

from src.game import config
from src.ui.coords import LetterboxTransform
from src.ui.effects import EffectTracker
from src.ui.renderer import Renderer, button_at

TICK_INTERVAL_MS = 16  # 約60回/秒

# キーの割り当て（AC-006-18）。同じ動作の2つのキーは同じ値に対応させる。
MOVE_KEYS = {Qt.Key_Left: -1, Qt.Key_A: -1, Qt.Key_Right: 1, Qt.Key_D: 1}  # key_move の direction
ROTATE_KEYS = {Qt.Key_Z: -1, Qt.Key_Q: -1, Qt.Key_X: 1, Qt.Key_E: 1}  # rotate_key の direction
DROP_KEY = Qt.Key_Space


class GameCanvas(QWidget):
    """ゲーム画面を、ウィンドウの大きさに合わせて縦横同じ倍率で描くウィジェット。

    view_provider は描画する GameView を返す関数（controller.view）。
    effects_provider は (時刻, 演出の一覧) を返す関数（省略すると演出なし。DES-018）。
    マウスの左ボタンの押下・移動（押している間）・解放を、ゲーム画面座標に換算して通知する
    （NFR-004-3）。ボタンを押していないときのカーソルの移動は通知しない（AC-006-17）。
    ホイールは OS が報告する縦の回転量（angleDelta().y()）をそのまま通知する（AC-006-11, AC-006-26）。
    """

    left_pressed = pyqtSignal(float, float)  # ゲーム画面座標
    left_moved = pyqtSignal(float, float)
    left_released = pyqtSignal()
    wheel_rotated = pyqtSignal(int)  # angleDelta().y()

    def __init__(self, view_provider, parent=None, effects_provider=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self._view_provider = view_provider
        self._effects_provider = effects_provider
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
            if self._effects_provider is None:
                self._renderer.draw(painter, self._view_provider(), transform)
            else:
                now, effects = self._effects_provider()
                self._renderer.draw(painter, self._view_provider(), transform, now=now, effects=effects)
        finally:
            painter.end()

    def mousePressEvent(self, event) -> None:
        transform = self.transform()
        if event.button() == Qt.LeftButton and transform is not None:
            self.left_pressed.emit(*transform.to_game(event.x(), event.y()))
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # マウスの追跡は無効（既定）なので、ボタンを押している間だけ呼ばれる
        transform = self.transform()
        if event.buttons() & Qt.LeftButton and transform is not None:
            self.left_moved.emit(*transform.to_game(event.x(), event.y()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.left_released.emit()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        self.wheel_rotated.emit(event.angleDelta().y())
        event.accept()


class MainWindow(QMainWindow):
    """アプリのウィンドウ。毎フレーム controller.tick(dt) を呼び、ゲーム画面を描画する。

    controller は DES-014 の GameController（tick(dt) と view() を持つもの）。
    """

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._effects = EffectTracker()  # 演出の判定（DES-018）
        self._started_at = QElapsedTimer()  # 演出の時刻（秒）の基準
        self._started_at.start()
        self._canvas = GameCanvas(controller.view, self, self._current_effects)
        self._canvas.left_pressed.connect(self._on_left_pressed)
        self._canvas.left_moved.connect(self._controller.drag_move)
        self._canvas.left_released.connect(self._controller.drag_end)
        self._canvas.wheel_rotated.connect(self._controller.wheel)
        self.setCentralWidget(self._canvas)
        self._held_rotate_keys: set[int] = set()  # 押している回転キー（Qt のキーコード）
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
        self._effects.update(self._controller.view(), self._now())
        self._canvas.update()

    def _now(self) -> float:
        """演出に使う時刻（秒、単調増加）。"""
        return self._started_at.elapsed() / 1000.0

    def _current_effects(self):
        now = self._now()
        return now, self._effects.active(now)

    def _on_left_pressed(self, gx: float, gy: float) -> None:
        """ボタン・サムネイルの上なら対応する controller のメソッドを呼ぶ（撮影・撮り直し・確定・
        再試行・候補の選択・再対戦）。それ以外はドラッグの開始として drag_start に渡す（AC-006-1）。
        クリックを drop には渡さない（AC-006-19）。"""
        button = button_at(self._controller.view(), gx, gy)
        if button is not None:
            # 演出の間はボタン・サムネイルのクリックを受け付けない（AC-001-5, AC-008-12, AC-008-13）
            if not self._effects.blocks_input(self._now()):
                getattr(self._controller, button.action)(*button.args)
            return
        self._controller.drag_start(gx, gy)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        is_repeat = event.isAutoRepeat()
        if key in MOVE_KEYS:
            # キーリピートも1回分として渡す（AC-006-5, AC-006-20）
            self._controller.key_move(MOVE_KEYS[key], is_repeat)
        elif key in ROTATE_KEYS:
            # リピートを回転量に反映しないのは controller（AimController）の役目（AC-006-21）
            if not is_repeat:
                self._held_rotate_keys.add(key)
            self._controller.rotate_key(ROTATE_KEYS[key], True, is_repeat)
        elif key == DROP_KEY:
            # 押し続けたときのリピートで、次のターンのオブジェクトまで落とさないようにする
            if not is_repeat:
                self._controller.drop()
        elif key == Qt.Key_F11 and not is_repeat:
            # 全画面表示の切り替え（NFR-004-2 の全画面表示を行うため。キーの割り当ては要確認）
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        key = event.key()
        if key in ROTATE_KEYS:
            is_repeat = event.isAutoRepeat()
            if not is_repeat:
                self._held_rotate_keys.discard(key)
            self._controller.rotate_key(ROTATE_KEYS[key], False, is_repeat)
        else:
            super().keyReleaseEvent(event)

    def changeEvent(self, event) -> None:
        """ウィンドウが非アクティブになったら、押している回転キーを離したものとして扱う。

        キーを押したまま別のウィンドウに切り替えると解放のイベントが届かず、回り続けるため。
        """
        if event.type() == QEvent.ActivationChange and not self.isActiveWindow():
            for key in sorted(self._held_rotate_keys):
                self._controller.rotate_key(ROTATE_KEYS[key], False, False)
            self._held_rotate_keys.clear()
        super().changeEvent(event)
