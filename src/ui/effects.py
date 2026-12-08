"""演出の判定 EffectTracker（DES-018、CR-001）。T-094。

毎フレーム MainWindow が controller.tick の後に update(view, now) を呼ぶ。前回の GameView との違いから
演出を起こし、Renderer は active(now) の結果で演出を描く。MainWindow は blocks_input(now) が True の間、
ボタン・サムネイルのクリックを controller に渡さない。

| 変化（前回 → 今回）                              | 演出                                   | クリック |
|--------------------------------------------------|----------------------------------------|----------|
| 最初の view、RESULT → RESULT 以外（対戦開始）    | first_player（先攻、1.5秒）            | 止める   |
| SIMULATING → CAMERA / CAMERA_ERROR（崩壊なし）   | safe（落とした人、1.0秒）→ turn（次の人、1.5秒） | 止める |
| SIMULATING → RESULT（崩壊）                      | collapse（崩した人、1.0秒）            | 止める   |
| RESULT の間（collapse の後）                     | confetti（勝者。RESULT の間続く）      | 止めない |

ゲームの状態は変えない（view を読むだけ）。時刻は引数の now（秒、単調増加）だけで扱い、時計を自分で読まない。
PyQt5 には依存しない。

対応REQ: REQ-001（AC-001-5）、REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）
"""

from dataclasses import dataclass

from src.game.controller import GameState, GameView

# 演出の長さ（秒）。requirements.md v1.1 の暫定値で、試遊で調整する
FIRST_PLAYER_SECONDS = 1.5  # 「先攻はプレイヤーN！」（AC-001-5）
TURN_SECONDS = 1.5  # 「プレイヤーNのターン！」（AC-001-5）
SAFE_SECONDS = 1.0  # 「セーフ！」（AC-008-12）
COLLAPSE_SECONDS = 1.0  # 画面の揺れと「崩壊！」（AC-008-13）
CONFETTI_CYCLE_SECONDS = 4.0  # 紙吹雪の1周期。RESULT の間は繰り返す（AC-009-7）

FIRST_PLAYER = "first_player"
TURN = "turn"
SAFE = "safe"
COLLAPSE = "collapse"
CONFETTI = "confetti"

_TURN_START_STATES = (GameState.CAMERA, GameState.CAMERA_ERROR)


@dataclass(frozen=True)
class Effect:
    """その時刻に表示する演出。"""

    kind: str  # first_player / turn / safe / collapse / confetti
    player: int  # 演出の対象のプレイヤー（色と文字に使う）
    progress: float  # 演出の始めからの割合（0.0〜1.0）。confetti は1周期の中での割合


@dataclass(frozen=True)
class _Scheduled:
    kind: str
    player: int
    start: float
    end: float

    def is_active(self, now: float) -> bool:
        return self.start <= now < self.end


class EffectTracker:
    """GameView の変化から演出を起こし、時刻ごとの演出とクリックの停止を返す（DES-018）。"""

    def __init__(self) -> None:
        self._previous: GameView | None = None
        self._scheduled: list[_Scheduled] = []  # クリックを止める、長さの決まった演出
        self._confetti: tuple[int, float] | None = None  # (勝者, 開始時刻)

    def update(self, view: GameView, now: float) -> None:
        """前回の view との違いから演出を起こす。同じ状態が続く間は何もしない。"""
        previous = self._previous
        self._previous = view
        if previous is None or (previous.state == GameState.RESULT and view.state != GameState.RESULT):
            # 対戦開始（起動後の最初の対戦・再対戦。AC-001-5）
            self._confetti = None
            self._scheduled = [_Scheduled(FIRST_PLAYER, view.turn_player, now, now + FIRST_PLAYER_SECONDS)]
        elif previous.state == GameState.SIMULATING and view.state in _TURN_START_STATES:
            # 崩壊なしで確定し、ターンが交代した（AC-008-12 → AC-001-5）
            turn_start = now + SAFE_SECONDS
            self._scheduled = [
                _Scheduled(SAFE, previous.turn_player, now, turn_start),
                _Scheduled(TURN, view.turn_player, turn_start, turn_start + TURN_SECONDS),
            ]
        elif previous.state == GameState.SIMULATING and view.state == GameState.RESULT:
            # 崩壊（AC-008-13）。「崩壊！」の後に勝者の紙吹雪（AC-009-7）
            collapse_end = now + COLLAPSE_SECONDS
            self._scheduled = [_Scheduled(COLLAPSE, previous.turn_player, now, collapse_end)]
            self._confetti = (view.winner, collapse_end)

    def active(self, now: float) -> list[Effect]:
        """その時刻に表示する演出。"""
        effects = [
            Effect(item.kind, item.player, (now - item.start) / (item.end - item.start))
            for item in self._scheduled
            if item.is_active(now)
        ]
        if self._confetti is not None:
            winner, start = self._confetti
            if now >= start:
                cycle = ((now - start) % CONFETTI_CYCLE_SECONDS) / CONFETTI_CYCLE_SECONDS
                effects.append(Effect(CONFETTI, winner, min(max(cycle, 0.0), 1.0)))
        return effects

    def blocks_input(self, now: float) -> bool:
        """ボタン・サムネイルのクリックを受け付けない時間なら True（AC-001-5, AC-008-12, AC-008-13）。"""
        return any(item.is_active(now) for item in self._scheduled)
