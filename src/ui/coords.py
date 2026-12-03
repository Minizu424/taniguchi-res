"""ウィンドウ座標とゲーム画面座標の換算（DES-015）。

対応REQ: NFR-004（NFR-004-1〜NFR-004-3）、REQ-006（AC-006-1）
"""


class LetterboxTransform:
    """ゲーム画面（既定 1280×720）を縦横同じ倍率でウィンドウに収め、余白を黒い帯にする換算。

    - scale: ゲーム画面がウィンドウに収まる最大の倍率（NFR-004-2）。
    - offset: 黒い帯の幅 (x, y)。帯はウィンドウの左右（または上下）に同じ幅で置く。
    - to_game(to_window(p)) == p（誤差 1e-6 以内）。
    - ドラッグの移動量は to_game で換算した座標の差として M4 に渡す（NFR-004-3）。
    """

    def __init__(self, window_w: float, window_h: float,
                 game_w: int = 1280, game_h: int = 720) -> None:
        if window_w <= 0 or window_h <= 0:
            raise ValueError(
                f"ウィンドウの幅・高さは正の数: ({window_w!r}, {window_h!r})")
        self._scale = min(window_w / game_w, window_h / game_h)
        self._offset = (
            (window_w - game_w * self._scale) / 2,
            (window_h - game_h * self._scale) / 2,
        )

    @property
    def scale(self) -> float:
        """ゲーム画面の 1px がウィンドウの何ピクセルになるか。"""
        return self._scale

    @property
    def offset(self) -> tuple[float, float]:
        """黒い帯の幅 (x, y)。ゲーム画面の左上のウィンドウ座標でもある。"""
        return self._offset

    def to_game(self, wx: float, wy: float) -> tuple[float, float]:
        """ウィンドウ座標をゲーム画面座標に換算する。"""
        return ((wx - self._offset[0]) / self._scale,
                (wy - self._offset[1]) / self._scale)

    def to_window(self, gx: float, gy: float) -> tuple[float, float]:
        """ゲーム画面座標をウィンドウ座標に換算する。"""
        return (gx * self._scale + self._offset[0],
                gy * self._scale + self._offset[1])
