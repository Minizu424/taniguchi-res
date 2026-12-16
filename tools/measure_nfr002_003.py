"""NFR-002・NFR-003 の計測: 実際のウィンドウでのフレームレートと判定確定までの時間（T-089）。

リポジトリのいちばん上のフォルダで実行する（ウィンドウが開き、5種類の配置を順に落とす。1分ほどかかる）:

    python -m tools.measure_nfr002_003

- アプリと同じ GameController・PhysicsWorld・MainWindow（描画・演出を含む）を組み立てる。
  カメラは黒い画像を返す偽物、抽出は使わない。
- tests/data/layouts/ の配置ごとに、積まれた物体（最後以外）を置いて静止させ、判定確定（freeze）した
  状態を作る（T-045 のテストと同じ手順）。ウィンドウを表示して演出が終わるまで待ってから、最後の1個を
  落下操作と同じ手順（resume → add_piece → SIMULATING）で落とす。
- 落下から判定確定（撮影画面に戻る）または崩壊判定（RESULT）までの
  (1) 実際に描画したフレームの数と経過時間から平均フレームレート（NFR-002-1。対象は配置(3)）、
  (2) 経過時間（NFR-003-1。5種類すべて）を測る。
- 結果を Markdown の表で標準出力に出す（docs/reviews/acceptance_review.md に貼る。NFR-002-2, NFR-003-2）。

ゲームの内部の状態（_world・_state など）を直接操作して配置を作るため、計測専用のスクリプトとする。

対応REQ: NFR-002（NFR-002-1, NFR-002-2）、NFR-003（NFR-003-1, NFR-003-2）
"""

import random
import sys
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from src.game import config
from src.game.controller import GameController, GameState
from src.physics.layout import load_layout
from src.physics.world import PhysicsWorld
from src.ui.main_window import MainWindow
from tools.measure_nfr001 import ImageCamera, machine_info

LAYOUTS_DIR = Path(__file__).resolve().parents[1] / "tests" / "data" / "layouts"
LAYOUT_NAMES = {
    "01_single.json": "(1) 1個を落とす",
    "02_stack_10.json": "(2) 10個の上に落とす",
    "03_stack_30_vertices_300.json": "(3) 頂点数300の30個の上に落とす",
    "04_tall_rectangle.json": "(4) 細長い物体を縦に落とす",
    "05_l_u_interlock.json": "(5) 凹形状どうしを組み合わせる",
}
FPS_LAYOUT = "03_stack_30_vertices_300.json"  # NFR-002-1 の対象
FPS_MIN = 30.0  # NFR-002-1
SETTLE_LIMIT = 10.0  # NFR-003-1
STACK_SETTLE_DT = 1 / 60
STACK_SETTLE_MAX = 10.0  # 積まれた状態を作るときに静止を待つ上限（秒、シミュレーション時間）
WAIT_BEFORE_DROP_MS = 3000  # ウィンドウを表示してから落とすまで（対戦開始の演出が終わるのを待つ）
WAIT_AFTER_END_MS = 500
GIVE_UP_MS = 20000  # 落下からこの時間たっても終わらなければ打ち切る


class NoExtractor:
    """抽出は使わない（計測の対象外）。"""

    def extract_candidates(self, image):
        raise RuntimeError("この計測では抽出を使わない")


def build_controller(layout_path: Path):
    """配置ファイルの積まれた状態を作った controller と、落とす (形状, 位置) を返す。"""
    camera = ImageCamera()
    camera.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    controller = GameController(camera, NoExtractor(), lambda: PhysicsWorld(config.PHYSICS_CONFIG),
                                random.Random(0), config)
    controller.start()
    world = controller._world
    layout = load_layout(str(layout_path))
    stacked, drop = layout[:-1], layout[-1]
    for index, (shape, pose) in enumerate(stacked):
        piece_id = world.add_piece(shape, pose)
        controller._placed_shapes[piece_id] = shape
        controller._placed_players[piece_id] = 1 + index % 2
    if stacked:
        for _ in range(int(STACK_SETTLE_MAX / STACK_SETTLE_DT)):
            world.step(STACK_SETTLE_DT)
            if world.has_floor_contact():
                raise RuntimeError(f"{layout_path.name}: 積まれた状態を作る途中で床に触れた")
            if world.is_settled():
                break
        else:
            raise RuntimeError(f"{layout_path.name}: 積まれた状態が静止しない")
        world.freeze()  # 判定確定（AC-007-6）
    return controller, drop, len(stacked)


def measure(app: QApplication, layout_path: Path) -> dict:
    controller, (shape, pose), stacked_count = build_controller(layout_path)
    window = MainWindow(controller)
    canvas = window._canvas
    record = {"frames": 0, "start": None, "end": None, "sim_seconds": 0.0, "outcome": "打ち切り"}

    original_paint = canvas.paintEvent

    def counting_paint(event):
        original_paint(event)
        if record["start"] is not None and record["end"] is None:
            record["frames"] += 1

    canvas.paintEvent = counting_paint

    end_timer = QTimer()
    end_timer.setSingleShot(True)
    end_timer.timeout.connect(app.quit)

    original_tick = controller.tick

    def watching_tick(dt):
        simulating = controller.view().state == GameState.SIMULATING
        original_tick(dt)
        if record["start"] is None or record["end"] is not None or not simulating:
            return
        record["sim_seconds"] += dt
        state = controller.view().state
        if state != GameState.SIMULATING:
            record["end"] = time.perf_counter()
            record["outcome"] = "判定確定" if state == GameState.CAMERA else "崩壊判定"
            end_timer.start(WAIT_AFTER_END_MS)

    controller.tick = watching_tick
    window._timer.timeout.disconnect()
    window._timer.timeout.connect(window._on_tick)  # 差し替えた tick を呼ぶようにつなぎ直す

    def drop():
        # 落下操作と同じ手順（controller._drop_held_piece）。2ターン目以降は先に resume（AC-007-6）
        if controller._placed_shapes:
            controller._world.resume()
        piece_id = controller._world.add_piece(shape, pose)
        controller._placed_shapes[piece_id] = shape
        controller._placed_players[piece_id] = 1 + stacked_count % 2
        controller._state = GameState.SIMULATING
        record["start"] = time.perf_counter()

    # この配置の計測が終わったら止めるタイマー（次の配置の計測中に発火させない）
    drop_timer = QTimer()
    drop_timer.setSingleShot(True)
    drop_timer.timeout.connect(drop)
    give_up_timer = QTimer()
    give_up_timer.setSingleShot(True)
    give_up_timer.timeout.connect(app.quit)

    window.show()
    drop_timer.start(WAIT_BEFORE_DROP_MS)
    give_up_timer.start(WAIT_BEFORE_DROP_MS + GIVE_UP_MS)
    app.exec_()
    drop_timer.stop()
    give_up_timer.stop()
    window._timer.stop()
    window.close()

    end = record["end"] if record["end"] is not None else time.perf_counter()
    seconds = end - record["start"]
    return {
        "name": LAYOUT_NAMES.get(layout_path.name, layout_path.name),
        "file": layout_path.name,
        "pieces": stacked_count + 1,
        "seconds": seconds,
        "sim_seconds": record["sim_seconds"],
        "frames": record["frames"],
        "fps": record["frames"] / seconds if seconds > 0 else 0.0,
        "outcome": record["outcome"],
        "window": f"{window.width()}×{window.height()}",
    }


def main() -> int:
    app = QApplication(sys.argv)
    results = [measure(app, path) for path in sorted(LAYOUTS_DIR.glob("*.json"))]
    screen = app.primaryScreen()

    print(f"- 計測日時: {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"- {machine_info()}")
    print("- 機種: （手で記入）")
    print(f"- 画面: {screen.size().width()}×{screen.size().height()}（表示スケール {screen.devicePixelRatio():g}）、"
          f"ウィンドウ {results[0]['window']}（Qt の論理ピクセル）")
    print("- 計測した区間: 落下（add_piece して SIMULATING にした時点）から、判定確定（撮影画面に戻る）または"
          "崩壊判定（RESULT）まで。フレームは実際に描画した回数（paintEvent）")
    print()
    print("| 配置 | 物体の数 | 結果 | 確定までの時間（秒） | シミュレーション時間（秒） | フレーム数 | 平均フレームレート（fps） | NFR-003-1（10秒以内） | NFR-002-1（30fps以上） |")
    print("|------|----------|------|----------------------|----------------------------|------------|---------------------------|----------------------|------------------------|")
    ok_all = True
    for r in results:
        nfr003 = "○" if r["outcome"] == "判定確定" and r["seconds"] <= SETTLE_LIMIT else (
            "対象外（崩壊）" if r["outcome"] == "崩壊判定" else "×")
        nfr002 = ("○" if r["fps"] >= FPS_MIN else "×") if r["file"] == FPS_LAYOUT else "（参考）"
        ok_all &= nfr003 != "×" and nfr002 != "×"
        print(f"| {r['name']} | {r['pieces']} | {r['outcome']} | {r['seconds']:.2f} | {r['sim_seconds']:.2f} | "
              f"{r['frames']} | {r['fps']:.1f} | {nfr003} | {nfr002} |")
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())
