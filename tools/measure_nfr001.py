"""NFR-001 の計測: 撮影画像の確定から選択画面（またはメッセージ）までの時間（T-088）。

リポジトリのいちばん上のフォルダで実行する:

    python -m tools.measure_nfr001
    python -m tools.measure_nfr001 --sheets <フォルダ>   # T-087 の目視判定用の画像も書き出す

- アプリと同じ GameController・Extractor（FastSAM-s・YOLO の ONNX、GPU なし）を組み立てる。
  カメラだけは偽物にして、data/test_images/extraction/ の20枚を順に「撮影」させる。
- 1枚ごとに shoot() で撮影し、confirm_shot()（抽出 → ゲーム内形状 → サムネイル）にかかった時間を測る。
  confirm_shot() が終わると画面は SELECT（選択画面）または CAMERA（メッセージ）になっている。
  画面の再描画（1フレーム、約16ms）は含まない。
- 対戦の最初のターンを計測から除かない（NFR-001-2）。1枚目はアプリ起動後の最初の確定になる。
- 結果を Markdown の表で標準出力に出す（docs/reviews/acceptance_review.md に貼る。NFR-001-3）。

--sheets を付けると、各画像に候補の輪郭を色分けして描いた画像を書き出す（AC-003-2・AC-003-4 の目視判定用）。

対応REQ: NFR-001（NFR-001-1, NFR-001-2, NFR-001-3）、AC-003-2, AC-003-4, AC-003-8（目視判定の準備）
"""

import argparse
import os
import platform
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.game import config
from src.game.controller import GameController, GameState
from src.physics.world import PhysicsWorld
from src.vision.extraction import Extractor

IMAGES_DIR = Path(__file__).resolve().parents[1] / "data" / "test_images" / "extraction"
LIMIT_SECONDS = 5.0  # NFR-001-1

# 候補の輪郭の色（BGR）。候補の番号の順に使う
CONTOUR_COLORS = [
    (0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255),
    (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
]


class ImageCamera:
    """data/test_images/ の画像を「撮影」させる偽のカメラ（DES-001 と同じ open/read/close）。"""

    def __init__(self) -> None:
        self.frame = None
        self._opened = False

    def open(self) -> bool:
        self._opened = True
        return True

    def read(self):
        return self.frame if self._opened else None

    def close(self) -> None:
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened


class RecordingExtractor:
    """Extractor をそのまま呼び、最後の結果を残す（目視判定用の画像を描くため。時間にはほぼ影響しない）。"""

    def __init__(self, extractor: Extractor) -> None:
        self._extractor = extractor
        self.last = None

    def extract_candidates(self, image):
        self.last = self._extractor.extract_candidates(image)
        return self.last


def machine_info() -> str:
    """OS・CPU・メモリ（分かる範囲）。機種は手で書き足す。"""
    cpu = platform.processor() or platform.machine()
    memory = "不明"
    if sys.platform == "darwin":
        import subprocess
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
        mem_bytes = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
        if mem_bytes.isdigit():
            memory = f"{int(mem_bytes) / 1024 ** 3:.0f}GB"
    elif sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = f"{status.ullTotalPhys / 1024 ** 3:.0f}GB"
    return (f"OS: {platform.system()} {platform.release()}（{platform.version()}） / CPU: {cpu} / "
            f"メモリ: {memory} / Python {platform.python_version()} / OpenCV {cv2.__version__}")


def draw_sheet(image: np.ndarray, result, path: Path) -> None:
    """撮影画像（正規化後）の上に、候補の輪郭を候補ごとの色で描いて保存する。"""
    sheet = image.copy()
    for index, candidate in enumerate(result.candidates if result else []):
        color = CONTOUR_COLORS[index % len(CONTOUR_COLORS)]
        contour = np.round(candidate.contour).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(sheet, [contour], True, color, 3, cv2.LINE_AA)
        x, y, _, _ = candidate.bbox
        cv2.putText(sheet, str(index + 1), (x + 4, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    label = f"method: {result.method if result else 'error'} / candidates: {len(result.candidates) if result else 0}"
    cv2.putText(sheet, label, (10, sheet.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(sheet, label, (10, sheet.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheets", type=Path, help="目視判定用の画像を書き出すフォルダ（T-087）")
    args = parser.parse_args(argv)

    images = sorted(IMAGES_DIR.glob("*.jpg"))
    if not images:
        print(f"テスト画像がありません: {IMAGES_DIR}", file=sys.stderr)
        return 1
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)

    load_start = time.perf_counter()
    extractor = RecordingExtractor(Extractor(
        config.MODEL_PATH, config.YOLO_SCORE_MIN, config.CLASSIC_MIN_AREA_RATIO,
        fastsam_model_path=config.FASTSAM_MODEL_PATH, fastsam_params=config.FASTSAM_PARAMS,
    ))
    load_seconds = time.perf_counter() - load_start

    camera = ImageCamera()
    controller = GameController(camera, extractor, lambda: PhysicsWorld(config.PHYSICS_CONFIG),
                                random.Random(), config)
    controller.start()

    rows = []
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"画像を読めません: {path}", file=sys.stderr)
            return 1
        camera.frame = frame
        controller.shoot()
        assert controller.view().state == GameState.REVIEW, path.name
        shot = controller.view().shot_image
        start = time.perf_counter()
        controller.confirm_shot()
        seconds = time.perf_counter() - start
        view = controller.view()
        screen = "選択画面" if view.state == GameState.SELECT else f"メッセージ（{view.message}）"
        rows.append((path.name, seconds, screen, len(view.thumbnails), extractor.last.method if extractor.last else "-"))
        if args.sheets:
            draw_sheet(shot, extractor.last, args.sheets / f"{path.stem}_candidates.jpg")
        controller.retake()  # 次の画像は同じ対戦の撮影画面から撮る

    times = [r[1] for r in rows]
    print(f"- 計測日時: {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"- {machine_info()}")
    print(f"- 機種: （手で記入）")
    print(f"- モデルの読み込み（起動時、ウィンドウ表示の前。参考）: {load_seconds:.2f} 秒")
    print(f"- 計測した区間: 確定操作（confirm_shot）の開始から、選択画面またはメッセージの状態になるまで。"
          f"画面の再描画（1フレーム）は含まない。1枚目が対戦の最初のターン")
    print()
    print("| 順番 | 画像 | 時間（秒） | 表示された画面 | 候補の数 | 抽出の方法 | 5秒以内 |")
    print("|------|------|------------|----------------|----------|------------|---------|")
    for i, (name, seconds, screen, count, method) in enumerate(rows, 1):
        ok = "○" if seconds <= LIMIT_SECONDS else "×"
        print(f"| {i} | {name} | {seconds:.2f} | {screen} | {count} | {method} | {ok} |")
    print()
    print(f"最大 {max(times):.2f} 秒、平均 {sum(times) / len(times):.2f} 秒、"
          f"5秒以内 {sum(t <= LIMIT_SECONDS for t in times)}/{len(times)} 枚")
    return 0 if max(times) <= LIMIT_SECONDS else 2


if __name__ == "__main__":
    sys.exit(main())
