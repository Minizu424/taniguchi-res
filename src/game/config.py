"""定数の一元管理（design.md 3.4）。

要求仕様書の暫定値・確定値はすべてここに置き、他のモジュールには引数として渡す。
試遊で決める値（TBD-27・30・32）は仮の値を置き、コメントに「仮」と TBD 番号を書く。
"""

from pathlib import Path

from src.physics.world import PhysicsConfig
from src.shape.piece_shape import SizeParams
from src.vision.extraction import FastSamParams

# プロジェクトのルート（src/game/config.py から2つ上）
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- ゲーム画面（NFR-004-1） ---
SCREEN_W = 1280
SCREEN_H = 720

# --- 落下前の位置と表示範囲（REQ-006） ---
DROP_CENTROID_SCREEN_Y = 80  # 落下前のオブジェクトの重心の画面 y（AC-006-7、暫定）
MIN_GAP = 150  # タワーの最上部との最小の余白 px（AC-006-9、暫定）
SCROLL_SECONDS = 0.5  # スクロールにかける時間 秒（AC-006-24、暫定）

# --- 制限時間（REQ-006） ---
TIME_LIMIT_SECONDS = 30  # AC-006-13
WARNING_SECONDS = 5  # 残り時間を警告表示する秒数（AC-006-27）

# --- 操作（REQ-006） ---
KEY_MOVE_PX = 10.0  # 仮（TBD-30）。キー1回あたりの移動量 px（AC-006-5）
ROTATE_SPEED_DEG = 90.0  # 仮（TBD-32）。回転キーの回転速度 度/秒（AC-006-12）
WHEEL_DEG_PER_NOTCH = 5.0  # 仮（TBD-32）。ホイール1単位あたりの角度 度（AC-006-11）
WHEEL_UNIT = 120  # ホイールの回転量の1単位（AC-006-11）

# --- 物体の抽出（REQ-003） ---
YOLO_SCORE_MIN = 0.5  # YOLO の信頼度の下限（AC-003-5、暫定）
CLASSIC_MIN_AREA_RATIO = 0.01  # 従来手法の候補の面積の下限（画像の面積に対する比。AC-003-6、暫定）
MODEL_PATH = str(_PROJECT_ROOT / "models" / "yolov8n-seg.onnx")  # REQ-003 備考
CAPTURE_LONG_SIDE = 1280  # 撮影画像の正規化後の長辺（design.md 9章 D-05）
FASTSAM_MODEL_PATH = str(_PROJECT_ROOT / "models" / "FastSAM-s.onnx")  # REQ-003 備考（TBD-40、CR-003）

# FastSAM-s の抽出と後処理の値（M1 に渡す。AC-003-9）。値はすべて暫定値（TBD-45、CR-003）。試遊で見直す。
FASTSAM_PARAMS = FastSamParams(
    conf=0.4,  # FastSAM の信頼度の下限
    nms_iou=0.7,  # 重複した領域を除く NMS の IoU の閾値
    min_area_ratio=0.005,  # 面積の下限（撮影画像に対する比。(a)）
    max_area_ratio=0.5,  # 面積の上限（撮影画像に対する比。(a)）
    hand_inside_ratio=0.6,  # 人のマスクの中に入る割合（(b)）
    contain_ratio=0.8,  # 包含・破片の統合の割合（(c)(d)）
    edge_band=0.15,  # 画面の端の帯の幅（(e)）
    max_candidates=8,  # 候補の最大数（(f)）
)

# --- ゲーム内形状（REQ-005） ---
MAX_VERTICES = 300  # AC-005-11

# 大きさのパラメータ（M2 に渡す）。値はすべて暫定値（TBD-27、CR-002）。試遊で見直す。
SIZE_PARAMS = SizeParams(
    base_scale=0.15,  # 暫定値（TBD-27、CR-002）。撮影画像のピクセル → ゲーム画面の px（AC-005-4）
    area_min=2500.0,  # 暫定値（TBD-27、CR-002）。px²（AC-005-6）
    area_max=20000.0,  # 暫定値（TBD-27、CR-002）。px²（AC-005-6）
    length_min=50.0,  # 暫定値（TBD-27、CR-002）。px（AC-005-7）
    length_max=180.0,  # 暫定値（TBD-27、CR-002）。px（AC-005-7）
    max_vertices=MAX_VERTICES,
)

# 物理演算の設定（M3 に渡す）。値は design.md 3.3 の既定値（TBD-34〜36 の暫定値）。
PHYSICS_CONFIG = PhysicsConfig()
