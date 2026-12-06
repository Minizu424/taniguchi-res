"""定数の一元管理（design.md 3.4）。

要求仕様書の暫定値・確定値はすべてここに置き、他のモジュールには引数として渡す。
試遊で決める値（TBD-27・30・32）は仮の値を置き、コメントに「仮」と TBD 番号を書く。
"""

from pathlib import Path

from src.physics.world import PhysicsConfig
from src.shape.piece_shape import SizeParams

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

# --- ゲーム内形状（REQ-005） ---
MAX_VERTICES = 300  # AC-005-11

# 大きさのパラメータ（M2 に渡す）。値はすべて仮（TBD-27）。
# 面積・長さは requirements.md TBD-27 の例（土台の幅 500px を基準に、
# 面積は幅の2乗の 1%〜15%、長さは幅の 10%〜50%）から置いた。
SIZE_PARAMS = SizeParams(
    base_scale=0.5,  # 仮（TBD-27）。撮影画像のピクセル → ゲーム画面の px
    area_min=2500.0,  # 仮（TBD-27）。px²（500² × 1%）
    area_max=37500.0,  # 仮（TBD-27）。px²（500² × 15%）
    length_min=50.0,  # 仮（TBD-27）。px（500 × 10%）
    length_max=250.0,  # 仮（TBD-27）。px（500 × 50%）
    max_vertices=MAX_VERTICES,
)

# 物理演算の設定（M3 に渡す）。値は design.md 3.3 の既定値（TBD-34〜36 の暫定値）。
PHYSICS_CONFIG = PhysicsConfig()
