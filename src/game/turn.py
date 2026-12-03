"""ターンと勝利数の管理（DES-011）。

対応REQ: REQ-001（AC-001-1〜AC-001-4）、REQ-009（AC-009-3〜AC-009-6）
"""

import random

PLAYERS = (1, 2)


class TurnManager:
    """先攻の決定・ターン交代・勝利数を管理する。

    - 勝利数はアプリの起動時（作成時）に (0, 0) で、start_match では0に戻さない（AC-009-3, AC-009-5）。
    - 勝利数はファイルに保存しない（AC-009-6）。
    - 先攻の決定に前回の結果を使わない（AC-001-4）。
    """

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._turn_player = PLAYERS[0]
        self._wins = [0, 0]

    @property
    def turn_player(self) -> int:
        """現在のターンプレイヤー（1 または 2）。"""
        return self._turn_player

    @property
    def wins(self) -> tuple[int, int]:
        """(プレイヤー1, プレイヤー2) の勝利数。"""
        return (self._wins[0], self._wins[1])

    def start_match(self) -> int:
        """先攻を rng.choice([1, 2]) で決め、返す（AC-001-1, AC-001-4）。"""
        self._turn_player = self._rng.choice([1, 2])
        return self._turn_player

    def next_turn(self) -> int:
        """ターンプレイヤーを交代し、新しいターンプレイヤーを返す（AC-001-2）。"""
        self._turn_player = 3 - self._turn_player
        return self._turn_player

    def finish(self, loser: int) -> int:
        """勝者の勝利数を1増やし、勝者を返す（AC-009-4）。

        Raises:
            ValueError: loser が 1・2 以外のとき。
        """
        if loser not in PLAYERS or isinstance(loser, bool):
            raise ValueError(f"loser は 1 または 2: {loser!r}")
        winner = 3 - loser
        self._wins[winner - 1] += 1
        return winner
