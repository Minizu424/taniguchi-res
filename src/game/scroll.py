"""表示範囲のスクロール（DES-013）。

対応REQ: REQ-006（AC-006-9, AC-006-10, AC-006-23, AC-006-24, AC-006-28）
"""

# 経過時間の足し算で生じる誤差を吸収するための許容値（秒）
_TIME_EPS = 1e-9


class ViewScroller:
    """ターン開始時に表示範囲（view_top_y）を上方向へなめらかにスクロールする。

    - plan で、余白が min_gap 以上になる view_top_y を計算する（AC-006-9）。
      余白 = (tower_top_y − view_top_y) − (drop_screen_y + piece_bottom_offset)
      piece_bottom_offset は落下前のオブジェクトの重心から下端までの距離（px、下向きが正）。
    - start / update で、開始位置から終了位置まで seconds 秒かけて直線的に動かす（AC-006-24）。
    - 拡大率は扱わない。物理演算上の位置には触れない（AC-006-10）。
    """

    def __init__(self, min_gap: float = 150, seconds: float = 0.5) -> None:
        self._min_gap = min_gap
        self._seconds = seconds
        self._from_y = 0.0
        self._to_y = 0.0
        self._current_y = 0.0
        self._elapsed = 0.0
        self._scrolling = False

    def plan(self, view_top_y: float, tower_top_y: float,
             piece_bottom_offset: float, drop_screen_y: float) -> float:
        """スクロール後の view_top_y を返す。余白が min_gap 以上なら現在値を返す。"""
        piece_bottom_screen_y = drop_screen_y + piece_bottom_offset
        gap = (tower_top_y - view_top_y) - piece_bottom_screen_y
        if gap >= self._min_gap:
            return view_top_y
        # 余白がちょうど min_gap になる位置。gap < min_gap なので現在値より小さい（上方向）。
        return tower_top_y - piece_bottom_screen_y - self._min_gap

    def start(self, from_y: float, to_y: float) -> None:
        """from_y から to_y へのスクロールを始める。"""
        self._from_y = from_y
        self._to_y = to_y
        self._current_y = from_y
        self._elapsed = 0.0
        self._scrolling = True

    def update(self, dt: float) -> float:
        """dt 秒進め、現在の view_top_y を返す。seconds 経過後は to_y に一致する。"""
        if not self._scrolling:
            return self._current_y
        self._elapsed += dt
        if self._elapsed >= self._seconds - _TIME_EPS:
            self._current_y = self._to_y
            self._scrolling = False
        else:
            ratio = self._elapsed / self._seconds
            self._current_y = self._from_y + (self._to_y - self._from_y) * ratio
        return self._current_y

    def is_scrolling(self) -> bool:
        """スクロール中なら True。"""
        return self._scrolling
