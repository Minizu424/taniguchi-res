"""M4 game のターンと勝利数 TurnManager（DES-011）のテスト。T-049。"""

import importlib
import os
import random
import tempfile
import unittest


def load_turn_manager():
    """src.game.turn.TurnManager を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.game.turn").TurnManager


SEEDS = (0, 1, 2, 7, 42, 2026)


class TestFirstPlayer(unittest.TestCase):
    def test_req_001_start_match_uses_rng_choice(self):
        """REQ-001 AC-001-1, AC-001-4: 先攻は rng.choice([1, 2]) の値で、turn_player もその値。"""
        TurnManager = load_turn_manager()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                expected = random.Random(seed).choice([1, 2])
                manager = TurnManager(random.Random(seed))
                self.assertEqual(manager.start_match(), expected)
                self.assertEqual(manager.turn_player, expected)

    def test_req_001_first_player_ignores_previous_result(self):
        """REQ-001 AC-001-4: 前回の勝敗・先攻を変えても、同じ乱数の状態なら同じ先攻になる。"""
        TurnManager = load_turn_manager()
        for seed in SEEDS:
            expected = random.Random(seed).choice([1, 2])
            for loser in (1, 2):
                for extra_turns in (0, 1):
                    with self.subTest(seed=seed, loser=loser, extra_turns=extra_turns):
                        rng = random.Random(seed + 1000)
                        manager = TurnManager(rng)
                        manager.start_match()
                        for _ in range(extra_turns):
                            manager.next_turn()
                        manager.finish(loser)
                        rng.setstate(random.Random(seed).getstate())
                        self.assertEqual(manager.start_match(), expected)
                        self.assertEqual(manager.turn_player, expected)


class TestTurnChange(unittest.TestCase):
    def test_req_001_next_turn_alternates_players(self):
        """REQ-001 AC-001-2: next_turn() でターンプレイヤーが 1↔2 で交代する。"""
        TurnManager = load_turn_manager()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                manager = TurnManager(random.Random(seed))
                first = manager.start_match()
                second = 3 - first
                self.assertEqual(manager.next_turn(), second)
                self.assertEqual(manager.turn_player, second)
                self.assertEqual(manager.next_turn(), first)
                self.assertEqual(manager.turn_player, first)


class TestWins(unittest.TestCase):
    def test_req_009_wins_start_at_zero(self):
        """REQ-009 AC-009-3: 作成直後の wins は (0, 0)。"""
        TurnManager = load_turn_manager()
        manager = TurnManager(random.Random(0))
        self.assertEqual(manager.wins, (0, 0))

    def test_req_009_finish_increments_only_winner(self):
        """REQ-009 AC-009-4: finish(敗者) で勝者の勝利数だけが1増え、勝者を返す。"""
        TurnManager = load_turn_manager()
        manager = TurnManager(random.Random(0))
        manager.start_match()
        self.assertEqual(manager.finish(1), 2)
        self.assertEqual(manager.wins, (0, 1))

        manager = TurnManager(random.Random(0))
        manager.start_match()
        self.assertEqual(manager.finish(2), 1)
        self.assertEqual(manager.wins, (1, 0))

    def test_req_009_start_match_keeps_wins(self):
        """REQ-009 AC-009-5: start_match() で wins が0に戻らない。"""
        TurnManager = load_turn_manager()
        manager = TurnManager(random.Random(0))
        manager.start_match()
        manager.finish(1)
        manager.start_match()
        self.assertEqual(manager.wins, (0, 1))
        manager.finish(2)
        manager.start_match()
        self.assertEqual(manager.wins, (1, 1))

    def test_req_009_finish_rejects_invalid_loser(self):
        """REQ-009: finish に 1・2 以外を渡すと ValueError（DES-011 例外）。"""
        TurnManager = load_turn_manager()
        manager = TurnManager(random.Random(0))
        manager.start_match()
        for loser in (3, 0):
            with self.subTest(loser=loser):
                with self.assertRaises(ValueError):
                    manager.finish(loser)


class TestNoFiles(unittest.TestCase):
    def test_req_009_no_files_are_created(self):
        """REQ-009 AC-009-6: 一連の操作でファイルが作られない（一時ディレクトリで確認）。"""
        TurnManager = load_turn_manager()
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                manager = TurnManager(random.Random(0))
                manager.start_match()
                manager.next_turn()
                manager.finish(1)
                manager.start_match()
                manager.next_turn()
                manager.finish(2)
                _ = manager.wins, manager.turn_player
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
