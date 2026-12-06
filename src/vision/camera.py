"""M1 vision: PC 内蔵カメラの起動・映像取得・再試行（DES-001、REQ-002）。

T-018 で Camera を定義した。失敗は例外ではなく戻り値（False / None）で表す。
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Camera:
    """PC 内蔵カメラ（DES-001）。作っただけでは起動せず、open() で起動する。"""

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._capture = None

    def open(self) -> bool:
        """カメラを起動する。成功なら True、失敗なら False（例外は出さない）。

        何度呼んでもよい（再試行、AC-002-7）。起動中に呼んだ場合は、そのまま True を返す。
        """
        if self.is_opened():
            return True
        self.close()
        try:
            capture = cv2.VideoCapture(self.device_index)
        except cv2.error:
            logger.exception("カメラを起動できません: device_index=%s", self.device_index)
            return False
        try:
            opened = bool(capture.isOpened())
        except cv2.error:
            logger.exception("カメラの状態を取得できません: device_index=%s", self.device_index)
            opened = False
        if not opened:
            self._release(capture)
            return False
        self._capture = capture
        return True

    def read(self) -> np.ndarray | None:
        """最新の1フレームを BGR uint8 (H, W, 3) で返す。取得できなければ None（例外は出さない）。"""
        if self._capture is None:
            return None
        try:
            ok, frame = self._capture.read()
        except cv2.error:
            logger.exception("フレームを取得できません: device_index=%s", self.device_index)
            return None
        if not ok or frame is None:
            return None
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            return None
        return frame

    def close(self) -> None:
        """カメラを停止する。何度呼んでもよい。close() の後は is_opened() が False。"""
        capture, self._capture = self._capture, None
        if capture is not None:
            self._release(capture)

    def is_opened(self) -> bool:
        """カメラが起動中なら True。"""
        if self._capture is None:
            return False
        try:
            return bool(self._capture.isOpened())
        except cv2.error:
            return False

    @staticmethod
    def _release(capture) -> None:
        try:
            capture.release()
        except cv2.error:
            logger.exception("カメラを解放できません")
