"""M5 ui の演出の判定 EffectTracker（DES-018、CR-001）のテスト。T-093。

GameView と時刻（秒）は固定の値を渡す。演出の長さは requirements.md v1.1 の暫定値
（対戦開始・ターン交代 1.5秒、セーフ！ 1.0秒、崩壊！ 1.0秒）。
"""

import importlib
import unittest

from src.game.controller import GameState, GameView

FIRST_PLAYER_SECONDS = 1.5  # AC-001-5
TURN_SECONDS = 1.5  # AC-001-5
SAFE_SECONDS = 1.0  # AC-008-12
COLLAPSE_SECONDS = 1.0  # AC-008-13
EPS = 1e-3


def load_tracker_class():
    """src.ui.effects.EffectTracker を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.ui.effects").EffectTracker


def make_view(state: GameState, turn_player: int = 1, winner: int | None = None) -> GameView:
    """演出の判定に使う欄だけを決めた GameView。"""
    in_result = state == GameState.RESULT
    return GameView(
        state=state,
        turn_player=turn_player,
        wins=(0, 0),
        preview_frame=None,
        shot_image=None,
        thumbnails=[],
        message=None,
        view_top_y=0.0,
        held_piece=None,
        placed_pieces=[],
        remaining_seconds=None,
        time_warning=False,
        winner=winner if in_result else None,
        result_message="オブジェクトが床に落ちたため崩壊しました" if in_result else None,
    )


def kinds(tracker, now: float) -> list[tuple[str, int]]:
    """その時刻の演出を (kind, player) の一覧にする。"""
    return [(effect.kind, effect.player) for effect in tracker.active(now)]


class EffectTestCase(unittest.TestCase):
    def new_tracker(self, first_view: GameView | None = None, now: float = 100.0):
        """EffectTracker を作る。first_view を渡すと、その時刻に最初の update をし、
        対戦開始の演出が終わった時刻を返す。"""
        tracker = load_tracker_class()()
        if first_view is None:
            return tracker, now
        tracker.update(first_view, now)
        end = now + FIRST_PLAYER_SECONDS
        tracker.update(first_view, end + EPS)
        return tracker, end + EPS

    def assert_only(self, tracker, now, expected):
        self.assertEqual(kinds(tracker, now), expected, f"t = {now}")


class TestFirstPlayer(EffectTestCase):
    """T-093 (1)(2): 対戦開始の演出。"""

    def test_req_001_first_view_starts_first_player_effect(self):
        """REQ-001 AC-001-5: 最初の view で first_player（先攻）が1.5秒起き、その間はクリックを止める。"""
        for first in (1, 2):
            with self.subTest(first=first):
                tracker, t0 = self.new_tracker()
                view = make_view(GameState.CAMERA, first)
                tracker.update(view, t0)
                for t in (t0, t0 + 0.75, t0 + FIRST_PLAYER_SECONDS - EPS):
                    tracker.update(view, t)  # 毎フレーム呼ばれても始め直さない
                    self.assert_only(tracker, t, [("first_player", first)])
                    self.assertTrue(tracker.blocks_input(t))
                t = t0 + FIRST_PLAYER_SECONDS + EPS
                tracker.update(view, t)
                self.assert_only(tracker, t, [])
                self.assertFalse(tracker.blocks_input(t))

    def test_req_001_first_view_in_camera_error_also_starts_first_player(self):
        """REQ-001 AC-001-5: 起動時にカメラが使えず CAMERA_ERROR でも、対戦開始の演出が起きる。"""
        tracker, t0 = self.new_tracker()
        tracker.update(make_view(GameState.CAMERA_ERROR, 2), t0)
        self.assert_only(tracker, t0, [("first_player", 2)])
        self.assertTrue(tracker.blocks_input(t0))

    def test_req_001_rematch_starts_first_player_effect(self):
        """REQ-001 AC-001-5, REQ-009 AC-009-1: RESULT → CAMERA（再対戦）で first_player（新しい先攻）が1.5秒起きる。"""
        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 1))
        result = make_view(GameState.RESULT, 1, winner=2)
        tracker.update(result, t)  # 崩壊
        tracker.update(result, t + 3.0)
        self.assert_only(tracker, t + 3.0, [("confetti", 2)])
        t1 = t + 3.0
        view = make_view(GameState.CAMERA, 2)
        tracker.update(view, t1)
        self.assert_only(tracker, t1, [("first_player", 2)])  # 紙吹雪は止まる
        self.assertTrue(tracker.blocks_input(t1))
        tracker.update(view, t1 + FIRST_PLAYER_SECONDS - EPS)
        self.assertTrue(tracker.blocks_input(t1 + FIRST_PLAYER_SECONDS - EPS))
        tracker.update(view, t1 + FIRST_PLAYER_SECONDS + EPS)
        self.assert_only(tracker, t1 + FIRST_PLAYER_SECONDS + EPS, [])
        self.assertFalse(tracker.blocks_input(t1 + FIRST_PLAYER_SECONDS + EPS))


class TestSafeAndTurn(EffectTestCase):
    """T-093 (3): 静止（セーフ！）とターン交代の演出。"""

    def check_safe_then_turn(self, after_state: GameState):
        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 1))
        self.assert_only(tracker, t, [])
        t0 = t + 2.0
        view = make_view(after_state, 2)
        tracker.update(view, t0)
        for dt in (0.0, 0.5, SAFE_SECONDS - EPS):
            tracker.update(view, t0 + dt)
            self.assert_only(tracker, t0 + dt, [("safe", 1)])  # 落としたプレイヤー
            self.assertTrue(tracker.blocks_input(t0 + dt))
        for dt in (SAFE_SECONDS + EPS, SAFE_SECONDS + 0.75, SAFE_SECONDS + TURN_SECONDS - EPS):
            tracker.update(view, t0 + dt)
            self.assert_only(tracker, t0 + dt, [("turn", 2)])  # 新しいターンプレイヤー
            self.assertTrue(tracker.blocks_input(t0 + dt))
        end = t0 + SAFE_SECONDS + TURN_SECONDS + EPS
        tracker.update(view, end)
        self.assert_only(tracker, end, [])
        self.assertFalse(tracker.blocks_input(end))

    def test_req_008_settle_shows_safe_then_turn(self):
        """REQ-008 AC-008-12, REQ-001 AC-001-5: SIMULATING → CAMERA で safe が1.0秒、続けて turn が1.5秒起き、その間クリックを止める。"""
        self.check_safe_then_turn(GameState.CAMERA)

    def test_req_008_settle_to_camera_error_shows_safe_then_turn(self):
        """REQ-008 AC-008-12, REQ-001 AC-001-5: SIMULATING → CAMERA_ERROR（交代の直後にカメラが使えない）でも同じ。"""
        self.check_safe_then_turn(GameState.CAMERA_ERROR)

    def test_req_008_safe_uses_player_who_dropped(self):
        """REQ-008 AC-008-12: safe はプレイヤー2が落としたらプレイヤー2、turn はプレイヤー1。"""
        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 2))
        tracker.update(make_view(GameState.CAMERA, 1), t)
        self.assert_only(tracker, t, [("safe", 2)])
        tracker.update(make_view(GameState.CAMERA, 1), t + SAFE_SECONDS + EPS)
        self.assert_only(tracker, t + SAFE_SECONDS + EPS, [("turn", 1)])


class TestCollapseAndConfetti(EffectTestCase):
    """T-093 (4): 崩壊と紙吹雪の演出。"""

    def test_req_008_collapse_then_confetti(self):
        """REQ-008 AC-008-13, REQ-009 AC-009-7: SIMULATING → RESULT で collapse が1.0秒（クリックを止める）、その後 RESULT の間 confetti（勝者）が続く。"""
        for loser, winner in ((1, 2), (2, 1)):
            with self.subTest(loser=loser):
                tracker, t = self.new_tracker(make_view(GameState.SIMULATING, loser))
                t0 = t + 2.0
                view = make_view(GameState.RESULT, loser, winner=winner)
                tracker.update(view, t0)
                for dt in (0.0, 0.5, COLLAPSE_SECONDS - EPS):
                    tracker.update(view, t0 + dt)
                    self.assert_only(tracker, t0 + dt, [("collapse", loser)])
                    self.assertTrue(tracker.blocks_input(t0 + dt))
                for dt in (COLLAPSE_SECONDS + EPS, 5.0, 60.0):
                    tracker.update(view, t0 + dt)
                    self.assert_only(tracker, t0 + dt, [("confetti", winner)])
                    self.assertFalse(tracker.blocks_input(t0 + dt))  # 再対戦ボタンを押せる


class TestNoEffect(EffectTestCase):
    """T-093 (5): ほかの変化では演出が起きない。"""

    def test_req_001_other_transitions_start_no_effect(self):
        """REQ-001 AC-001-5（DES-018）: CAMERA → REVIEW → SELECT → SCROLLING → AIMING → SIMULATING などでは演出が起きず、クリックを止めない。"""
        tracker, t = self.new_tracker(make_view(GameState.CAMERA, 1))
        sequence = [
            GameState.REVIEW, GameState.CAMERA, GameState.REVIEW, GameState.SELECT, GameState.CAMERA,
            GameState.REVIEW, GameState.SELECT, GameState.SCROLLING, GameState.AIMING, GameState.SIMULATING,
        ]
        for state in sequence:
            t += 0.5
            tracker.update(make_view(state, 1), t)
            with self.subTest(state=state.name):
                self.assert_only(tracker, t, [])
                self.assertFalse(tracker.blocks_input(t))

    def test_req_001_camera_error_and_retry_start_no_effect(self):
        """REQ-001 AC-001-5（DES-018）: CAMERA ⇄ CAMERA_ERROR（ターンプレイヤーは同じ）では演出が起きない。"""
        tracker, t = self.new_tracker(make_view(GameState.CAMERA, 2))
        for state in (GameState.CAMERA_ERROR, GameState.CAMERA, GameState.CAMERA_ERROR):
            t += 0.5
            tracker.update(make_view(state, 2), t)
            self.assert_only(tracker, t, [])
            self.assertFalse(tracker.blocks_input(t))

    def test_req_001_no_effect_before_first_update(self):
        """DES-018: update の前は演出がなく、クリックを止めない。"""
        tracker, t = self.new_tracker()
        self.assert_only(tracker, t, [])
        self.assertFalse(tracker.blocks_input(t))


class TestProgress(EffectTestCase):
    """T-093 (6): 演出の進み具合 progress。"""

    def progress(self, tracker, now, kind):
        found = [effect.progress for effect in tracker.active(now) if effect.kind == kind]
        self.assertEqual(len(found), 1, f"{kind} at t = {now}")
        return found[0]

    def test_req_001_progress_goes_from_0_to_1(self):
        """REQ-001 AC-001-5, REQ-008 AC-008-12, AC-008-13: progress は演出の始めで 0.0、半分で 0.5、終わりで 1.0 に近づく。"""
        tracker, t0 = self.new_tracker()
        view = make_view(GameState.CAMERA, 1)
        tracker.update(view, t0)
        self.assertAlmostEqual(self.progress(tracker, t0, "first_player"), 0.0, delta=1e-6)
        self.assertAlmostEqual(self.progress(tracker, t0 + FIRST_PLAYER_SECONDS / 2, "first_player"), 0.5, delta=1e-6)
        self.assertAlmostEqual(self.progress(tracker, t0 + FIRST_PLAYER_SECONDS - EPS, "first_player"), 1.0, delta=0.01)

        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 1))
        tracker.update(make_view(GameState.CAMERA, 2), t)
        self.assertAlmostEqual(self.progress(tracker, t, "safe"), 0.0, delta=1e-6)
        self.assertAlmostEqual(self.progress(tracker, t + SAFE_SECONDS / 2, "safe"), 0.5, delta=1e-6)
        turn_start = t + SAFE_SECONDS
        self.assertAlmostEqual(self.progress(tracker, turn_start + EPS, "turn"), 0.0, delta=0.01)
        self.assertAlmostEqual(self.progress(tracker, turn_start + TURN_SECONDS / 2, "turn"), 0.5, delta=1e-6)

        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 1))
        tracker.update(make_view(GameState.RESULT, 1, winner=2), t)
        self.assertAlmostEqual(self.progress(tracker, t, "collapse"), 0.0, delta=1e-6)
        self.assertAlmostEqual(self.progress(tracker, t + COLLAPSE_SECONDS / 2, "collapse"), 0.5, delta=1e-6)
        self.assertAlmostEqual(self.progress(tracker, t + COLLAPSE_SECONDS - EPS, "collapse"), 1.0, delta=0.01)

    def test_req_001_progress_stays_within_0_and_1(self):
        """DES-018: progress はいつでも 0.0 以上 1.0 以下（紙吹雪のように続く演出も含む）。"""
        tracker, t = self.new_tracker(make_view(GameState.SIMULATING, 1))
        view = make_view(GameState.RESULT, 1, winner=2)
        tracker.update(view, t)
        for dt in (0.0, 0.3, 0.99, 1.01, 2.0, 30.0, 600.0):
            tracker.update(view, t + dt)
            for effect in tracker.active(t + dt):
                self.assertGreaterEqual(effect.progress, 0.0)
                self.assertLessEqual(effect.progress, 1.0)


if __name__ == "__main__":
    unittest.main()
