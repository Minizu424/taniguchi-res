# 設計書: Pictower

- バージョン: v1.5
- 対応する要求仕様書: docs/specs/requirements.md v1.11

> 前提: 言語は Python 3.10 以上、画像処理は OpenCV（cv2）と NumPy、GUI は PyQt5 とする（AGENTS.md の例に従う。正式な記入は人間が行う）。2D 物理演算には pymunk を使う（採用は確定済み。9章 D-01）。

## 1. 全体構成（モジュール構成図）

5つのモジュールに分ける。矢印は「呼び出す（依存する）」向きを表す。担当者は空欄とし、チームで決める。

```
                 ┌──────────────────────────────┐
  マウス・キー → │ M5 ui（PyQt5 の画面・描画・入力） │ 担当: 
                 └──────────────┬───────────────┘
                                │ 入力イベント（ゲーム画面座標）／ 毎フレーム tick(dt)
                                ▼  描画用スナップショット（GameView）
                 ┌──────────────────────────────┐
                 │ M4 game（状態遷移・ターン・操作・ │ 担当: 
                 │          制限時間・スクロール）    │
                 └──┬───────────┬───────────┬────┘
                    │撮影・抽出  │形状の生成  │物理演算
                    ▼           ▼           ▼
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │ M1 vision     │ │ M2 shape      │ │ M3 physics    │
        │ カメラ・背景除去│ │ 輪郭→ゲーム内 │ │ 重力・衝突・  │
        │ ・輪郭抽出     │ │ 形状・サムネイル│ │ 静止・崩壊判定 │
        └──────────────┘ └──────────────┘ └──────────────┘
         担当:              担当:              担当: 本田
```

データの流れ（1ターン）:
1. M4 が M1 の `Camera` から映像を取り、M5 が撮影画面に表示する（REQ-002）。
2. 撮影が確定すると、M4 が M1 の `extract_candidates` を呼び、候補（マスク・輪郭・切り抜き画像）を得る（REQ-003）。
3. M4 が M2 の `build_piece_shape` と `make_thumbnail` で各候補のゲーム内形状とサムネイルを作り、M5 が選択画面に並べる（REQ-004, REQ-005）。
4. 選択後、M4 がスクロール・位置・角度・制限時間を管理し（REQ-006）、落下操作で M3 の `PhysicsWorld` にオブジェクトを加える（REQ-007）。
5. M4 が毎フレーム M3 を進め、崩壊（床との接触）と静止を判定し、ターン交代または勝敗表示へ進む（REQ-001, REQ-008, REQ-009）。

3人で分担する場合の目安: M1 と M2 は画像処理、M3 は物理演算、M4 と M5 はゲームの流れと画面にまとまっている。M4 は M1〜M3 の公開インタフェースだけに依存するため、偽物（テスト用の代替オブジェクト）を使えば他のモジュールの完成を待たずに開発・テストできる。

## 2. モジュールと責務
| モジュール（ファイル） | 責務 | 担当者 | 依存してよいもの |
|------------------------|------|--------|------------------|
| M1 vision（`src/vision/camera.py`, `src/vision/extraction.py`） | PC 内蔵カメラの起動・映像取得・再試行。撮影画像からの物体領域の抽出（FastSAM-s を主軸にし、YOLO と従来手法は補助と戻しに使う。CR-003）。切り抜き画像の作成 | | OpenCV（cv2, cv2.dnn）、NumPy、`models/yolov8n-seg.onnx`、`models/FastSAM-s.onnx` |
| M2 shape（`src/shape/piece_shape.py`） | 輪郭からゲーム内形状（頂点列）を作る。頂点数の上限（300）への間引き、基準倍率による拡大・縮小、面積・長さの制限。選択画面用のサムネイル作成 | | NumPy、OpenCV（cv2.resize などの画像操作のみ） |
| M3 physics（`src/physics/world.py`, `src/physics/layout.py`） | 重力・衝突の2D物理演算。凹形状の衝突（凸多角形への分解）、物理演算の停止・再開、床との接触（崩壊）の判定、静止の判定、タワーの最上部の高さ | 本田 | pymunk（D-01）、NumPy、M2 の `PieceShape`（データ型のみ）、Python 標準ライブラリ（json, math, numbers など） |
| M4 game（`src/game/controller.py`, `src/game/turn.py`, `src/game/aim.py`, `src/game/scroll.py`, `src/game/config.py`） | 画面の状態遷移、先攻の決定・ターン交代・勝利数、落下前の位置・角度の操作と制限時間、表示範囲のスクロール。定数（暫定値・試遊で決める値）の一元管理 | | M1・M2・M3 の公開インタフェース、Python 標準ライブラリ（random, math, dataclasses, enum）。**PyQt5 には依存しない** |
| M5 ui（`src/ui/main_window.py`, `src/ui/renderer.py`, `src/ui/coords.py`, `src/ui/effects.py`, `src/main.py`） | ウィンドウ・各画面の表示、入力イベントの受け取りとゲーム画面座標への換算、表示倍率の計算と黒い帯、毎フレームの `tick` 呼び出し。演出（対戦開始・ターン交代・静止・崩壊・紙吹雪）の判定と描画 | | PyQt5、NumPy、M4 の公開インタフェース（`GameController` と `GameView`） |

## 3. データ構造

### 3.1 画像の表現
| 名前 | 形式 | 説明 |
|------|------|------|
| カメラ画像・撮影画像 | `numpy.ndarray`、形状 `(H, W, 3)`、`uint8`、BGR | OpenCV の標準形式。撮影時に長辺が 1280 ピクセルになるよう縦横比を保って縮小・拡大して正規化する（9章 D-05） |
| マスク | `numpy.ndarray`、形状 `(H, W)`、`uint8`、値は 0（背景）か 255（物体） | 撮影画像と同じ大きさ |
| 切り抜き画像 | `numpy.ndarray`、形状 `(h, w, 4)`、`uint8`、BGRA | 物体の外接長方形で切り出し、背景部分のアルファを 0、物体部分を 255 とする |
| サムネイル | 切り抜き画像と同じ形式（BGRA） | ゲーム内オブジェクトと同じ縮尺に拡大・縮小したもの（AC-004-5） |

### 3.2 座標系
| 座標系 | 原点・向き | 単位 | 用途 |
|--------|-----------|------|------|
| 画像座標 | 撮影画像の左上。x は右、y は下 | 画像のピクセル | 輪郭・マスク |
| ワールド座標 | 初期表示の画面の左上。x は右、y は**下**（重力は +y 方向） | px（NFR-004 の1単位） | 物理演算、オブジェクトの位置 |
| ゲーム画面座標 | 表示中の画面（1280×720）の左上。x は右、y は下 | px | 入力、描画、AC-006-7・AC-006-9 の判定 |
| ウィンドウ座標 | PyQt5 のウィンドウの左上 | 論理ピクセル（Qt） | M5 の内部だけで使い、M4 には渡さない |

- ワールド座標とゲーム画面座標の関係: `screen_y = world_y - view_top_y`、`screen_x = world_x`。`view_top_y` は表示範囲の上端のワールド座標で、初期値は 0、上方向にスクロールすると減る（AC-006-9）。
- 角度: 度（degree）で表し、**正の値が画面上の右回り（時計回り）**。y が下向きの座標系で数学的に正の回転と一致する。
- 床と土台（ワールド座標。config で定義）: 床の上面 `FLOOR_Y = 700`。土台は x = 390〜890（幅 500、中心 640）、上面 y = 550、下面 y = 700（AC-008-5, AC-008-11）。物理演算上の床は画面の左右の外側まで十分に長く延ばす（9章 D-07）。

### 3.3 主なデータ型（`dataclasses` で定義する）
```
Candidate（M1 が作る）
  mask: ndarray (H, W) uint8            # 撮影画像と同じ大きさ
  contour: ndarray (N, 2) float64       # 画像座標。輪郭の点列（閉じた多角形、始点を末尾に重複させない）
  cutout: ndarray (h, w, 4) uint8       # 切り抜き画像（BGRA）
  bbox: tuple[int, int, int, int]       # (x, y, w, h) 画像座標
  source: Literal["fastsam", "yolo", "classic"]  # どの方法で得たか（破片をまとめた候補も "fastsam"）
  score: float                          # FastSAM・YOLO の信頼度（まとめた候補は、まとめるのに使った YOLO の検出の信頼度）。classic の場合は 1.0

ExtractionResult（M1 が作る）
  candidates: list[Candidate]           # 0 個以上
  method: Literal["fastsam", "yolo", "classic", "none"]   # "yolo"・"classic" は FastSAM の候補が残らず戻したとき（AC-003-6）

FastSamParams（M1 が定義し、M4 の config が持ち、M1 に渡す。既定値は持たない。AC-003-9。値は TBD-45）
  conf: float                           # FastSAM の信頼度の下限（0.4）
  nms_iou: float                        # 重複した領域を除く NMS の IoU の閾値（0.7。仕様に定めがないため実装で決めた値）
  min_area_ratio: float; max_area_ratio: float   # 面積の下限・上限（撮影画像に対する比。0.005・0.5。(a)）
  hand_inside_ratio: float              # 人のマスクの中に入る割合（0.6。(b)）
  contain_ratio: float                  # 包含・破片の統合の割合（0.8。(c)(d)）
  edge_band: float                      # 画面の端の帯の幅（撮影画像の幅・高さに対する比。0.15。(e)）
  max_candidates: int                   # 候補の最大数（8。(f)）

SizeParams（M4 の config が持ち、M2 に渡す）
  base_scale: float                     # 基準倍率。config の値は 0.15（AC-005-4。TBD-27・CR-002 の暫定値）
  area_min: float; area_max: float      # px²。config の値は 2500・20000（AC-005-6）
  length_min: float; length_max: float  # px。config の値は 50・180（AC-005-7）
  max_vertices: int = 300

PieceShape（M2 が作る）
  vertices: ndarray (M, 2) float64      # 重心（多角形の面としての重心。D-12）を原点とした頂点列（px）。M <= 300
  area: float                           # px²
  length: float                         # 頂点間の最大距離（px）
  scale: float                          # 画像のピクセル → px の最終倍率
  cutout: ndarray (h, w, 4) uint8       # 描画用の切り抜き画像（scale を適用済み、重心が画像のどこにあるかを centroid_in_cutout に持つ）
  centroid_in_cutout: tuple[float, float]  # 切り抜き画像の中での重心（D-12）の位置。cutout の左上を原点とし、右が +x・下が +y の px。vertices をこの値だけ平行移動すると、cutout の上の物体の輪郭に重なる（誤差 1px + 0.5×scale。輪郭の点は画素の中心を通るため、物体の端から半画素×scale だけ内側にある）

Pose（M3 が返す）
  x: float; y: float                    # 重心のワールド座標
  angle_deg: float                      # 右回りが正

PhysicsConfig（M4 の config が持ち、M3 に渡す）
  gravity: float = 900.0                # px/秒²（AC-007-1）
  density: float = 1.0                  # AC-007-4
  friction: float = 0.7; elasticity: float = 0.1   # AC-007-5。各形状に設定する値（実際に効く値は積 0.49・0.01）
  settle_speed: float = 2.0             # px/秒（AC-008-2）
  settle_angular_speed_deg: float = 1.0 # 度/秒
  settle_duration: float = 2.0          # 秒
  floor_y: float = 700.0
  base_rect: tuple[float, float, float, float] = (390.0, 550.0, 500.0, 150.0)  # x, y(上面), 幅, 高さ
  step_dt: float = 1/120                # 物理演算の固定時間刻み

GameView（M4 が毎フレーム作り、M5 が描画に使う。読み取り専用）
  state: GameState                      # 5章の状態
  turn_player: int                      # 1 または 2
  wins: tuple[int, int]                 # (プレイヤー1, プレイヤー2) の勝利数
  preview_frame: ndarray | None         # 撮影画面のカメラ映像（BGR）
  shot_image: ndarray | None            # 確認中の撮影画像（BGR）
  thumbnails: list[ndarray]             # 選択画面のサムネイル（BGRA）
  message: str | None                   # 「物体が見つかりません」「カメラを起動できません」など
  view_top_y: float                     # 現在の表示範囲の上端（ワールド座標）
  held_piece: tuple[PieceShape, Pose] | None   # 落下前のオブジェクト
  placed_pieces: list[tuple[PieceShape, Pose]] # 物理演算中・積まれたオブジェクト
  placed_players: list[int]             # placed_pieces と同じ順の、各オブジェクトを落としたプレイヤー（1 または 2。AC-001-6）
  remaining_seconds: int | None         # 残り時間（切り上げ済みの整数秒。AC-006-13）
  time_warning: bool                    # 残り5秒以下なら True（AC-006-27）
  winner: int | None                    # 勝者（RESULT のときのみ）
  result_message: str | None            # 「オブジェクトが床に落ちたため崩壊しました」（AC-008-10）
```

### 3.4 定数（`src/game/config.py`）
要求仕様書の暫定値・確定値はすべてここに置き、他のモジュールは引数として受け取る（直接ハードコードしない）。試遊で決める値（TBD-30・32）は仮の値を置き、コメントに「仮」と TBD 番号を書く。

| 定数 | 値 | 根拠 |
|------|----|------|
| `SCREEN_W`, `SCREEN_H` | 1280, 720 | NFR-004-1 |
| `DROP_CENTROID_SCREEN_Y` | 80 | AC-006-7（暫定） |
| `MIN_GAP` | 150 | AC-006-9（暫定） |
| `SCROLL_SECONDS` | 0.5 | AC-006-24（暫定） |
| `TIME_LIMIT_SECONDS` | 30 | AC-006-13 |
| `WARNING_SECONDS` | 5 | AC-006-27 |
| `KEY_MOVE_PX` | 仮の値 | AC-006-5（TBD-30） |
| `ROTATE_SPEED_DEG` | 仮の値 | AC-006-12（TBD-32） |
| `WHEEL_DEG_PER_NOTCH` | 仮の値 | AC-006-11（TBD-32） |
| `WHEEL_UNIT` | 120 | AC-006-11 |
| `YOLO_SCORE_MIN` | 0.5 | AC-003-5（暫定） |
| `CLASSIC_MIN_AREA_RATIO` | 0.01 | AC-003-6（暫定） |
| `MAX_VERTICES` | 300 | AC-005-11 |
| `MODEL_PATH` | `models/yolov8n-seg.onnx` | REQ-003 備考 |
| `FASTSAM_MODEL_PATH` | `models/FastSAM-s.onnx` | REQ-003 備考、TBD-40 |
| `FASTSAM_PARAMS`（`FastSamParams`） | `conf=0.4`、`nms_iou=0.7`、`min_area_ratio=0.005`、`max_area_ratio=0.5`、`hand_inside_ratio=0.6`、`contain_ratio=0.8`、`edge_band=0.15`、`max_candidates=8` | AC-003-9（暫定。TBD-45） |
| `CAPTURE_LONG_SIDE` | 1280 | 9章 D-05 |
| `SIZE_PARAMS`（`SizeParams`） | `base_scale=0.15`、`area_min=2500`、`area_max=20000`、`length_min=50`、`length_max=180`、`max_vertices=300` | AC-005-4, AC-005-6, AC-005-7（暫定。TBD-27・CR-002） |
| `PhysicsConfig` の各値 | 3.3 のとおり | TBD-34〜36 |

## 4. 公開インタフェース

> 型は Python の型ヒントで書く。`ndarray` は `numpy.ndarray`。ここに書いたもの以外はモジュール内部とし、他のモジュールから呼ばない。

### M1 vision

### DES-001: `Camera`（`src/vision/camera.py`）
- シグネチャ:
  - `Camera(device_index: int = 0)`
  - `open() -> bool`
  - `read() -> ndarray | None`
  - `close() -> None`
  - `is_opened() -> bool`
- 入力 / 出力: `open` はカメラを起動し、成功なら True。`read` は最新の1フレームを BGR `uint8` (H, W, 3) で返し、取得できなければ None。
- 事前条件 / 事後条件: `read` は `open` が True を返した後に呼ぶ。`close` 後は `is_opened()` が False。`open` は何度呼んでもよい（再試行、AC-002-7）。
- 例外: 送出しない。失敗は戻り値（False / None）で表す。
- 担当者:
- 対応REQ: REQ-002（AC-002-1, AC-002-4, AC-002-7）

### DES-002: `normalize_capture(image: ndarray, long_side: int = 1280) -> ndarray`（`src/vision/extraction.py`）
- 入力 / 出力: 撮影画像（BGR）を受け取り、縦横比を保って長辺が `long_side` になるよう拡大・縮小した BGR 画像を返す。
- 事前条件 / 事後条件: 入力は (H, W, 3) の `uint8`。出力の `max(H, W) == long_side`。
- 例外: 形式が違えば `ValueError`。
- 担当者:
- 対応REQ: REQ-003, REQ-005（AC-005-4 の基準倍率の前提をそろえる。9章 D-05）

### DES-003: `Extractor`（`src/vision/extraction.py`）
- シグネチャ:
  - `Extractor(model_path: str, score_min: float = 0.5, min_area_ratio: float = 0.01, fastsam_model_path: str | None = None, fastsam_params: FastSamParams | None = None)`
  - `extract_candidates(image: ndarray) -> ExtractionResult`
- 入力 / 出力: 正規化済みの撮影画像（BGR）を受け取り、候補の一覧を返す。
- `fastsam_model_path` を渡したとき（アプリの動作。CR-003）の処理の順序は次のとおり。
  1. FastSAM-s（ONNX、`cv2.dnn`）で領域を出す。出力は YOLOv8-seg と同じ形（`output0` が箱4＋クラス1＋マスク係数32、`output1` がマスクのプロトタイプ）で、マスクの復元は YOLO と同じ処理を使う。信頼度 `conf` 以上、NMS の IoU `nms_iou`。
  2. AC-003-9 の後処理 (a)〜(f) を順に適用する。(b) と (d) には、同じ撮影画像の YOLOv8n-seg の検出（信頼度 `score_min` 以上）を使う。(d) で使わない「面のクラス」は COCO の person・chair・couch・bed・dining table・tv・laptop とする（`extraction.py` の定数）。(d) でまとめた領域は、穴やすき間を埋めて外側の輪郭1本にする。「縁に触れる」は、マスクが撮影画像の縁から 2px 以内にあることとする。
  3. AC-003-11 のとおり、手・顔を物体から切り離して候補に加える（`extraction.py` の `_separate_people`。CR-005）。物体の候補から引く人のマスクは 5px 広げる（`PERSON_CUT_DILATE`）。手・顔の領域だけの候補は `source="fastsam"`、人全体の候補は `source="yolo"` とする。
  4. 候補が1つ以上残れば、それを返す（`method="fastsam"`。AC-003-5）。
  5. 1つも残らなければ、下の「`fastsam_model_path` が `None` のとき」と同じ処理の結果を返す（AC-003-6）。
- `fastsam_model_path` が `None` のとき（CR-003 より前の動作。既存のテストで使う）:
  1. YOLOv8n-seg（ONNX、`cv2.dnn`）で検出し、信頼度 `score_min` 以上の候補が1つ以上あれば、それだけを返す（`method="yolo"`）。
  2. 1つもなければ、従来手法（画像の外周から背景色を推定し、色の差で2値化し、輪郭を抽出する）を行い、面積が画像の `min_area_ratio` 以上の領域を返す（`method="classic"`）。
  3. どちらでも0個なら、空の一覧（`method="none"`）を返す（AC-003-3 の判断は M4 が行う）。
- 事前条件 / 事後条件: コンストラクタでモデルを読み込む（アプリの起動時に1回。NFR-001-2 の最初のターンの待ち時間を抑えるため）。各 `Candidate` の `contour` は外側の輪郭1本だけを持ち、点数は3以上。
- 例外: モデルファイル（YOLO・FastSAM のどちらでも）が読めない場合、コンストラクタが `ModelLoadError` を送出する（6章）。`fastsam_model_path` を渡して `fastsam_params` が `None` の場合は `ValueError`。
- 担当者: 中嶋亮介
- 対応REQ: REQ-003（AC-003-1〜AC-003-6、AC-003-9〜AC-003-11）、NFR-001

### DES-004: `make_cutout(image: ndarray, mask: ndarray) -> tuple[ndarray, tuple[int, int, int, int]]`（`src/vision/extraction.py`）
- 入力 / 出力: 撮影画像（BGR）とマスクから、物体の外接長方形で切り出した BGRA 画像（背景のアルファ 0）と bbox を返す。`Extractor` の内部でも使うが、テストのために公開する。
- 事前条件 / 事後条件: `image` と `mask` の H, W が一致し、マスクに 255 の画素が1つ以上ある。
- 例外: 条件を満たさなければ `ValueError`。
- 担当者:
- 対応REQ: REQ-003（AC-003-1）、REQ-004（AC-004-1）

### M2 shape

### DES-005: `decimate_contour(points: ndarray, max_points: int = 300) -> ndarray`（`src/shape/piece_shape.py`）
- 入力 / 出力: 輪郭の点列 (N, 2) を受け取る。N ≤ `max_points` ならそのまま（コピー）を返す。N > `max_points` なら、k = 0, 1, …, `max_points`−1 について ⌊k × N / `max_points`⌋ 番目の点を、順序を保って選んだ (`max_points`, 2) を返す。
- 事前条件 / 事後条件: N ≥ 3。凸包化・その他の簡略化は行わない。
- 例外: N < 3 なら `ValueError`。
- 担当者:
- 対応REQ: REQ-005（AC-005-2, AC-005-11）、NFR-002

### DES-006: `polygon_area(points: ndarray) -> float` / `max_length(points: ndarray) -> float`（`src/shape/piece_shape.py`）
- 入力 / 出力: 多角形の頂点列 (N, 2)。`polygon_area` は面積の絶対値、`max_length` は任意の2頂点間の距離の最大値（回転で変わらない）を返す。
- 事前条件 / 事後条件: N ≥ 3。
- 例外: N < 3 なら `ValueError`。
- 担当者:
- 対応REQ: REQ-005（AC-005-6, AC-005-7）

### DES-007: `build_piece_shape(candidate: Candidate, params: SizeParams) -> PieceShape`（`src/shape/piece_shape.py`）
- 入力 / 出力: 候補と大きさのパラメータから、ゲーム内形状を返す。手順は次のとおり。
  1. `decimate_contour` で頂点を300点以下にする。
  2. 頂点に `base_scale` を掛ける（AC-005-4）。
  3. 面積が `area_min` 未満・`area_max` 超なら、面積がその値に等しくなるよう縦横同じ倍率で拡大・縮小する（AC-005-5, AC-005-6）。
  4. 次に、長さが `length_min` 未満・`length_max` 超なら、長さがその値に等しくなるよう同様に拡大・縮小する（AC-005-7, AC-005-8。長さを優先）。
  5. 重心（多角形の面としての重心。頂点の座標の平均ではない。D-12）を原点に平行移動し、切り抜き画像を最終倍率で拡大・縮小して `PieceShape` を作る。`centroid_in_cutout` は、拡大・縮小後の切り抜き画像の左上を原点とした重心の位置（px）とする（3.3）。
- 事前条件 / 事後条件: `length_min ≤ result.length ≤ length_max`。凹形状の頂点はそのまま保つ（AC-005-9）。頂点数は `params.max_vertices` 以下。
- 例外: 輪郭の点数が3未満なら `ValueError`。
- 担当者:
- 対応REQ: REQ-005（AC-005-1〜AC-005-11）

### DES-008: `make_thumbnail(shape: PieceShape) -> ndarray`（`src/shape/piece_shape.py`）
- 入力 / 出力: ゲーム内形状から、ゲーム内と同じ縮尺（px と同じピクセル数）の BGRA サムネイルを返す。選択画面での表示倍率（ウィンドウの拡大・縮小）は M5 が全体に一律に掛ける。
- 事前条件 / 事後条件: 候補どうしの大きさの比が、ゲーム内オブジェクトの大きさの比と一致する。
- 例外: なし。
- 担当者:
- 対応REQ: REQ-004（AC-004-1, AC-004-5）

### M3 physics

### DES-009: `PhysicsWorld`（`src/physics/world.py`）
- シグネチャ:
  - `PhysicsWorld(config: PhysicsConfig)`
  - `add_piece(shape: PieceShape, pose: Pose) -> int` … 落下させるオブジェクトを加え、ID を返す
  - `step(dt: float) -> None` … `dt` 秒進める（内部では `config.step_dt` 刻みで繰り返す）
  - `freeze() -> None` / `resume() -> None` … 物理演算の停止・再開
  - `has_floor_contact() -> bool` … いずれかのオブジェクトの一部が床に接触しているか
  - `is_settled() -> bool` … 静止の条件を満たしたか
  - `poses() -> dict[int, Pose]` … 全オブジェクトの位置・角度
  - `tower_top_y() -> float` … 土台より上の全オブジェクトのうち最も高い点のワールド y。オブジェクトがなければ土台の上面
  - `clear() -> None` … 全オブジェクトを取り除く（土台・床は残す）
- 入力 / 出力: 上記のとおり。座標はワールド座標（3.2）。
- データ型の置き場所: `Pose` と `PhysicsConfig` は `src/physics/world.py` で定義する（M3 が M4 に依存しないため）。
- 事前条件 / 事後条件:
  - オブジェクトは凸多角形に分解して衝突形状を作り、凹みを埋めない（AC-005-9）。
  - 質量は面積×`density`、摩擦・反発は全オブジェクトと土台で共通（AC-007-4, AC-007-5）。床・土台・オブジェクトの各形状に `friction`・`elasticity` をそのまま設定する（接触で実際に効く値は2つの形状の値の積。CR-004）。
  - 物理演算の繰り返し回数（`Space.iterations`）を 50 にする（CR-004。pymunk の標準は 10）。
  - 土台・床・他のオブジェクトのいずれかと接触点のあるオブジェクトだけ、`step_dt` 刻みごとに速度・角速度に `CONTACT_DAMPING ** step_dt` を掛ける（1秒あたり 0.2 を残す）。空中を落ちているオブジェクトは減衰させない（AC-007-1, AC-007-7。CR-004）。
  - 繰り返し回数と接触中の減衰の値は、`src/physics/world.py` の定数 `SOLVER_ITERATIONS = 50`・`CONTACT_DAMPING = 0.2` とする（`COLLISION_SLOP`・`SLEEP_TIME_THRESHOLD` と同じ置き場所。`PhysicsConfig` の形は変えない）。
  - 落下前のオブジェクトは `add_piece` されるまで物理演算・床の判定の対象にならない（AC-006-3, AC-008-6）。
  - `freeze` 中は `step` を呼んでも位置・角度が変わらない。`resume` は全オブジェクトの速度・角速度を0にしてから再開する（AC-007-6）。
  - `is_settled` は `step` のたびに、全オブジェクトの並進速度 ≤ `settle_speed` かつ角速度 ≤ `settle_angular_speed_deg` の継続時間を数え、条件を外れたら0に戻す（AC-008-2, AC-008-7）。休止（スリープ）機能を有効にする（AC-007-7）。
  - 床は画面の左右の外側まで延ばす（9章 D-07）。
- 例外: 頂点数が3未満の形状を `add_piece` したら `ValueError`。
- 担当者: 本田
- 対応REQ: REQ-007（AC-007-1〜AC-007-7）、REQ-008（AC-008-1, AC-008-2, AC-008-5〜AC-008-8, AC-008-11）、NFR-002, NFR-003

### DES-010: `load_layout(path: str) -> list[tuple[PieceShape, Pose]]`（`src/physics/layout.py`）
- 入力 / 出力: NFR-003 のテスト用の配置ファイル（JSON）を読み、積まれた状態のオブジェクトと、最後に落とす1個を返す（最後の要素が落とす1個）。
- ファイル形式: `{"pieces": [{"vertices": [[x, y], ...], "x": 640.0, "y": 500.0, "angle_deg": 0.0}, ...]}`。頂点は重心を原点とした px。最後の要素が落とすオブジェクト。置き場所は `tests/data/layouts/`（5種類、NFR-003-1 の (1)〜(5)）。
- `PieceShape` の作り方: JSON には頂点しかないため、`vertices` 以外の項目は次のようにする。`area`（面積の絶対値）と `length`（任意の2頂点間の距離の最大値）は M3 の中で頂点から計算する。頂点はすでに px なので `scale = 1.0`、切り抜き画像はないので `cutout` は空の画像（形状 (1, 1, 4) の `uint8`、すべて0）、`centroid_in_cutout = (0.0, 0.0)` とする。
- 事前条件 / 事後条件: 各オブジェクトの頂点数は3以上。
- 例外: 形式が違えば `ValueError`。ファイルが存在しない場合は `FileNotFoundError`（形式の誤りではないため）。
- 担当者: 本田
- 対応REQ: NFR-003

### M4 game

### DES-011: `TurnManager`（`src/game/turn.py`）
- シグネチャ:
  - `TurnManager(rng: random.Random)`
  - `start_match() -> int` … 先攻を `rng.choice([1, 2])` で決め、返す
  - `next_turn() -> int` … ターンプレイヤーを交代し、新しいターンプレイヤーを返す
  - `finish(loser: int) -> int` … 勝者の勝利数を1増やし、勝者を返す
  - `turn_player: int`（読み取り専用）、`wins: tuple[int, int]`（読み取り専用）
- 事前条件 / 事後条件: `wins` はアプリの起動時に (0, 0) で、`start_match` で0に戻さない（AC-009-3, AC-009-5）。ファイルに保存しない（AC-009-6）。先攻の決定に前回の結果を使わない（AC-001-4）。
- 例外: `finish` に 1・2 以外を渡したら `ValueError`。
- 担当者:
- 対応REQ: REQ-001（AC-001-1〜AC-001-4）、REQ-009（AC-009-3〜AC-009-6）

### DES-012: `AimController`（`src/game/aim.py`）
- シグネチャ:
  - `AimController(shape: PieceShape, drop_y: float, config)` … 落下前のオブジェクトを、重心 x = 640・角度 0 で用意する。`drop_y` と `pose()` はゲーム画面座標（ワールド座標への換算は `GameController` が `view_top_y` を使って行う）
  - `drag_start(x: float, y: float) -> bool` … ゲーム画面座標。オブジェクトの輪郭の内側なら True を返してドラッグを始める
  - `drag_move(x: float, y: float) -> None` … 前回からの x の変化量だけ動かす（y は無視）
  - `drag_end() -> None`
  - `key_move(direction: int, is_repeat: bool) -> None` … direction は −1（左）/ +1（右）。キーリピートも1回分として動かす。ドラッグ中は無視
  - `rotate_key(direction: int, pressed: bool, is_repeat: bool) -> None` … direction は −1（左回り）/ +1（右回り）。リピートは無視
  - `wheel(angle_delta_y: int) -> None` … OS が報告する縦の回転量（Qt の `angleDelta().y()`）。正（上スクロール）で右回り
  - `request_drop() -> None`
  - `update(dt: float) -> bool` … 回転キーの連続回転と制限時間を進め、落下すべきとき（落下操作または時間切れ）に True を返す
  - `pose() -> Pose`、`remaining_seconds() -> int`（切り上げ）、`time_warning() -> bool`
- 事前条件 / 事後条件:
  - 位置は、回転後の全頂点が x = 0〜1280 に収まるよう常に制限する（AC-006-1, AC-006-8）。y は `drop_y` に固定（AC-006-7）。
  - キー1回の移動量・回転速度・ホイール1目盛りの角度は config の値を使う（AC-006-5, AC-006-11, AC-006-12）。
  - ホイールは回転量 ÷ 120 × 1目盛りの角度だけ回し、イベントの回数は使わない（AC-006-11, AC-006-25, AC-006-26）。
  - 制限時間は `update` が初めて呼ばれたときから数える。時間切れ後はすべての操作を無視する（AC-006-13〜AC-006-15, AC-006-27）。
  - クリックは落下に使わない（AC-006-19）。ドラッグ中も回転・落下を受け付け、落下時はドラッグを終える（AC-006-22）。
- 例外: なし（範囲外の direction は `ValueError`）。
- 担当者:
- 対応REQ: REQ-006（AC-006-1〜AC-006-8, AC-006-11〜AC-006-22, AC-006-25〜AC-006-27）

### DES-013: `ViewScroller`（`src/game/scroll.py`）
- シグネチャ:
  - `ViewScroller(min_gap: float = 150, seconds: float = 0.5)`
  - `plan(view_top_y: float, tower_top_y: float, piece_bottom_offset: float, drop_screen_y: float) -> float` … スクロール後の `view_top_y` を計算する。余白が `min_gap` 以上なら現在値を返す
  - `start(from_y: float, to_y: float) -> None`
  - `update(dt: float) -> float` … 現在の `view_top_y` を返す（開始位置から終了位置まで直線的に補間）
  - `is_scrolling() -> bool`
 - piece_bottom_offset: 落下前のオブジェクトの重心から下端（回転を含めた最も下の点）までの距離（px、下向きが正）。余白 = (tower_top_y − view_top_y) − (drop_screen_y + piece_bottom_offset)
- 事前条件 / 事後条件: 上方向（`view_top_y` が減る向き）にのみ動かす。`seconds` 経過後は `to_y` に一致する（AC-006-9, AC-006-24）。拡大率は扱わない。
- 例外: なし。
- 担当者:
- 対応REQ: REQ-006（AC-006-9, AC-006-10, AC-006-23, AC-006-24, AC-006-28）

### DES-014: `GameController`（`src/game/controller.py`）
- シグネチャ:
  - `GameController(camera: Camera, extractor: Extractor, world_factory: Callable[[], PhysicsWorld], rng: random.Random, config)`
  - `start() -> None` … アプリ起動時に呼ぶ。最初の対戦を始める
  - `tick(dt: float) -> None` … 毎フレーム M5 が呼ぶ。カメラ映像の取得、スクロール・操作・物理演算・判定を進める
  - `view() -> GameView` … 描画用のスナップショットを返す
  - 撮影・選択の操作: `shoot()`、`retake()`、`confirm_shot()`、`select_candidate(index: int)`、`retry_camera()`、`rematch()`
  - 落下前の操作（`AimController` への中継）: `drag_start(x, y)`、`drag_move(x, y)`、`drag_end()`、`key_move(direction, is_repeat)`、`rotate_key(direction, pressed, is_repeat)`、`wheel(angle_delta_y)`、`drop()`
- 入力 / 出力: 座標はゲーム画面座標。状態に合わない操作は無視する（例: SCROLLING 中の落下前の操作。AC-006-28）。
- 事前条件 / 事後条件: 状態遷移は5章のとおり。`view().placed_players` は `placed_pieces` と同じ長さ・同じ順で、各オブジェクトを `add_piece` したときのターンプレイヤーを入れる（AC-001-6）。カメラ起動失敗の表示中・再試行の前後で、ターンプレイヤーと積まれたオブジェクトを変えない（AC-002-8）。崩壊判定・勝敗表示ではスクロールしない（AC-008-10）。崩壊以外の条件で対戦を終えない（AC-008-9）。
- 例外: 送出しない。`Extractor` が予期しない例外を出した場合は6章のとおり扱う。
- 担当者:
- 対応REQ: REQ-001〜REQ-009 全体の流れ（特に AC-001-2, AC-001-3, AC-001-6, AC-002-2, AC-002-3, AC-002-5, AC-002-6, AC-002-8, AC-003-3, AC-004-2〜AC-004-4, AC-006-4, AC-008-3, AC-008-4, AC-008-9, AC-008-10, AC-009-1, AC-009-2）

### M5 ui

### DES-015: `LetterboxTransform`（`src/ui/coords.py`）
- シグネチャ:
  - `LetterboxTransform(window_w: float, window_h: float, game_w: int = 1280, game_h: int = 720)`
  - `scale: float`、`offset: tuple[float, float]`（読み取り専用）
  - `to_game(wx: float, wy: float) -> tuple[float, float]`
  - `to_window(gx: float, gy: float) -> tuple[float, float]`
- 入力 / 出力: ウィンドウの大きさ（Qt の論理ピクセル）から、縦横同じ倍率でゲーム画面が収まる最大の `scale` と、黒い帯の幅 `offset` を求め、座標を相互に換算する。
- 事前条件 / 事後条件: `to_game(to_window(p)) == p`（誤差 1e-6 以内）。ドラッグの移動量は `to_game` で換算した座標の差として M4 に渡す（NFR-004-3）。
- 例外: ウィンドウの幅・高さが0以下なら `ValueError`。
- 担当者:
- 対応REQ: NFR-004（NFR-004-1〜NFR-004-3）、REQ-006（AC-006-1）

### DES-016: `MainWindow`（`src/ui/main_window.py`）と `Renderer`（`src/ui/renderer.py`）
- シグネチャ:
  - `MainWindow(controller: GameController)` … `QMainWindow` を継承。`QTimer` で約60回/秒 `controller.tick(dt)` を呼び、`controller.view()` を描画する
  - `Renderer.draw(painter: QPainter, view: GameView, transform: LetterboxTransform) -> None`
  - 入力の中継: マウスの左ボタンの押下・移動・解放 → `drag_*`、キー（←/A, →/D, Z/Q, X/E, Space）→ `key_move` / `rotate_key` / `drop`（`QKeyEvent.isAutoRepeat()` を `is_repeat` に渡す）、ホイール → `wheel(event.angleDelta().y())`、ボタン（撮影・撮り直し・確定・再試行・再対戦）とサムネイルのクリック → 対応するメソッド
- 入力 / 出力: 各状態の画面（撮影、撮影画像の確認、選択、ゲーム、勝敗）を描画する。残り時間は `time_warning` が True なら赤、そうでなければ通常の色で表示する（AC-006-27）。両プレイヤーの勝利数とターンプレイヤーを常に表示する（AC-001-3, AC-009-3）。
- 事前条件 / 事後条件: M4 の公開インタフェース以外を呼ばない。ゲームのルール（判定・状態遷移）を持たない。
- 例外: なし。
- 担当者:
- 対応REQ: REQ-001〜REQ-009 の画面表示、NFR-002（描画のフレームレート）、NFR-004

### DES-018: `EffectTracker`（`src/ui/effects.py`）
- シグネチャ:
  - `EffectTracker()`
  - `update(view: GameView, now: float) -> None` … 毎フレーム、`MainWindow` が `tick` の後に呼ぶ。前回の `view` との違いから演出を起こす。`now` は秒（単調増加）
  - `active(now: float) -> list[Effect]` … その時刻に表示する演出。`Effect(kind: str, player: int, progress: float)`。`progress` は演出の始めからの割合（0.0〜1.0）
  - `blocks_input(now: float) -> bool` … 画面上のボタン・サムネイルのクリックを受け付けない時間なら True
- 演出の起こり方（前回の `view` → 今回の `view`）:
  | 変化 | 演出（kind・長さ） | クリック |
  |------|------------------|----------|
  | 最初の `view`、または RESULT → RESULT 以外（対戦開始・再対戦） | `first_player`（1.5秒、先攻のプレイヤー） | 受け付けない（AC-001-5） |
  | SIMULATING → CAMERA / CAMERA_ERROR（崩壊なしで確定） | `safe`（1.0秒、落としたプレイヤー）→ 続けて `turn`（1.5秒、新しいターンプレイヤー） | 受け付けない（AC-008-12, AC-001-5） |
  | SIMULATING → RESULT（崩壊） | `collapse`（1.0秒、落としたプレイヤー）。揺れの量は `progress` から決める | 受け付けない（AC-008-13） |
  | RESULT の間（`collapse` の後） | `confetti`（勝者。RESULT の間続く） | 受け付ける |
  | それ以外 | なし | 受け付ける |
- 入力 / 出力: 時間はすべて引数の `now` で扱い、時計を自分で読まない（テストで固定の値を渡すため）。演出の長さは `src/ui/effects.py` の定数（暫定値）。
- 事前条件 / 事後条件: ゲームの状態を変えない（`view` を読むだけ）。`Renderer` は `active()` の結果で演出を描き、`collapse` の間は勝敗のパネルを描かない（AC-008-13）。`MainWindow` は `blocks_input()` が True の間、ボタン・サムネイルのクリックを controller に渡さない。キー・ドラッグ・ホイールは止めない（演出は撮影画面と勝敗画面で起き、落下前の操作と重ならないため）。
- 例外: なし。
- 担当者: 伊藤優希
- 対応REQ: REQ-001（AC-001-5）、REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）

M5 の描画（DES-016）は、CR-001 により次も行う: プレイヤーの色（プレイヤー1 = 赤、プレイヤー2 = 青。`src/ui/renderer.py` の定数）、ヘッダーのターンプレイヤー表示（色の帯、文字の高さ 40px 以上）と外周の色枠（AC-001-7）、オブジェクトの縁（`held_piece` はターンプレイヤー、`placed_pieces[i]` は `placed_players[i]` の色。AC-001-6）、残り5秒以下の数字の拡大・縮小（AC-006-29）。

### DES-017: `main()`（`src/main.py`）
- 入力 / 出力: `Camera`・`Extractor`・`PhysicsWorld`・`GameController`・`MainWindow` を組み立て、アプリを起動する。`Extractor` には config の `MODEL_PATH`・`YOLO_SCORE_MIN`・`CLASSIC_MIN_AREA_RATIO` に加え、`FASTSAM_MODEL_PATH`・`FASTSAM_PARAMS` を渡す（CR-003）。
- 事前条件 / 事後条件: `Extractor` のモデル読み込みはウィンドウ表示前に行う。
- 例外: `ModelLoadError` は6章のとおりメッセージを表示して終了する。
- 担当者:
- 対応REQ: REQ-003（モデルの読み込み）、NFR-001

## 5. 画面の状態遷移
状態（`GameState`）: `CAMERA_ERROR`、`CAMERA`、`REVIEW`、`SELECT`、`SCROLLING`、`AIMING`、`SIMULATING`、`RESULT`

| 現在の状態 | イベント | 次の状態 | 備考 |
|------------|----------|----------|------|
| （起動） / RESULT | `start()` / `rematch()` | CAMERA または CAMERA_ERROR | 先攻をランダムに決める（AC-001-1）。再対戦では積まれたオブジェクトと撮影済みの物体を破棄（AC-009-1, AC-009-2）。勝利数は保持 |
| CAMERA_ERROR | `retry_camera()`（起動成功） | CAMERA | AC-002-7。対戦の状態は変えない（AC-002-8） |
| CAMERA_ERROR | `retry_camera()`（起動失敗） | CAMERA_ERROR | AC-002-7 |
| CAMERA | `shoot()` | REVIEW | その時点のフレームを正規化して保持（AC-002-2, DES-002） |
| CAMERA | カメラの映像が取れなくなった | CAMERA_ERROR | AC-002-4 |
| REVIEW | `retake()` | CAMERA | AC-002-3 |
| REVIEW | `confirm_shot()`（候補が1つ以上） | SELECT | `Extractor` → `build_piece_shape` → `make_thumbnail`。候補が1つでも SELECT（AC-004-3） |
| REVIEW | `confirm_shot()`（候補が0） | CAMERA | メッセージを表示。ターンプレイヤーは変えない（AC-003-3） |
| SELECT | `select_candidate(i)` | SCROLLING または AIMING | 余白が 150px 未満なら SCROLLING（AC-006-9）。それ以外は AIMING |
| SELECT | `retake()` | CAMERA | 候補をすべて破棄（AC-004-4） |
| SCROLLING | 0.5秒経過 | AIMING | スクロール中は操作を無視し、計時しない（AC-006-28）。AIMING で計時を開始（AC-006-13） |
| AIMING | `drop()` または時間切れ | SIMULATING | `PhysicsWorld.resume()`（2ターン目以降）→ `add_piece()`（AC-006-4, AC-006-14, AC-007-6） |
| SIMULATING | `has_floor_contact()` が True | RESULT | 静止を待たずに判定（AC-008-8）。ターンプレイヤーが敗者（AC-008-3）。勝利数を更新（AC-009-4） |
| SIMULATING | `is_settled()` が True | CAMERA または CAMERA_ERROR | `freeze()`（AC-007-6）→ ターン交代（AC-001-2）→ 撮影画面（AC-002-5） |
| RESULT | 落下前の操作 | RESULT | 受け付けない（AC-008-4） |

## 6. エラー処理の方針
- **カメラ**: `Camera.open()` / `read()` は例外を出さず、失敗を戻り値で返す。M4 は失敗したら CAMERA_ERROR に移り、メッセージと「再試行」ボタンを表示する。再試行の前後で対戦の状態を変えない（AC-002-4, AC-002-7, AC-002-8）。
- **物体が見つからない**: 例外ではなく、`ExtractionResult.method == "none"` で表す。M4 がメッセージを表示して CAMERA に戻る（AC-003-3）。
- **モデルファイルの読み込み失敗**: `Extractor` のコンストラクタが `ModelLoadError` を送出する（YOLO と FastSAM のどちらのモデルでも同じ）。`main()` はエラーメッセージ（モデルファイルの場所を含む）を表示してアプリを終了する。要求仕様書に定めがないため、9章 D-09 に記録し、人間に確認する。
- **抽出処理中の予期しない例外**（OpenCV の内部エラーなど）: M4 が捕まえ、「物体が見つからない」と同じ扱いにして撮り直しを促す。対戦の状態は変えない。
- **入力の範囲外の値**: 公開関数は `ValueError` を送出する（呼び出し側のバグとして扱う）。UI の操作による範囲外の位置は、例外にせず範囲内に制限する（AC-006-8）。
- 例外は握りつぶさず、捕まえた場所で必ずログ（標準ライブラリの `logging`）に出す。

## 7. テスト方針
- **実行方法**: `python -m unittest discover -s tests -v`（AGENTS.md の例。正式には人間が記入する）。
- **命名**: テスト関数名と docstring に REQ / NFR の ID を含める（例: `test_req_005_decimate_keeps_order_when_over_300`）。テストファイルはモジュールごとに `tests/test_vision.py`、`tests/test_shape.py`、`tests/test_physics.py`、`tests/test_game_*.py`、`tests/test_ui_coords.py` とする。
- **単体テストの範囲**:
  - M1: `normalize_capture`、`make_cutout`、従来手法の抽出（単色の背景に図形を描いた合成画像で、候補の数と面積を確認）。YOLO は `data/test_images/extraction/` の画像で、例外なく候補の一覧が返ることを確認する（品質は目視判定で確認）。FastSAM（CR-003）は、AC-003-9 の後処理の各規則を合成したマスクで確かめ（FastSAM と YOLO の推論結果は偽物に差し替える）、`data/test_images/extraction/`・`extraction_extra/` の画像で例外なく候補の一覧が返ることを確認する。AC-003-10 は `extraction_extra/` の画像と目視で決めた外接長方形で確かめる。
  - M2: 頂点の間引き（300以下はそのまま、300超は ⌊k×N/300⌋）、面積・長さの制限と優先順位、縦横比が保たれること、サムネイルの大きさの比。正解は手計算できる正方形・長方形・L字形で作る。
  - M3: 重力で落ちること、床との接触、静止の判定（継続時間のリセットを含む）、`freeze` 中に動かないこと、`resume` で速度が0になること、凹形状の衝突。NFR-003 は `tests/data/layouts/` の5種類の配置で、10秒（シミュレーション時間）以内に静止することを確認する。
  - M4: 偽物の `Camera`・`Extractor`・`PhysicsWorld` を注入し、`tick(dt)` に固定の値を渡して状態遷移・制限時間・スクロール・ターン交代・勝利数を確認する。乱数は `random.Random(固定値)` を渡す（ただし先攻の割合の統計は検証しない。AC-001-4）。
  - M5: `LetterboxTransform` の座標換算と、`EffectTracker` の演出の判定（固定の `GameView` と時刻を渡し、どの演出がいつまで起き、いつクリックを止めるか）を自動テストする（`tests/test_ui_effects.py`）。描画の見た目は手動テストで確認する。
- **テスト画像の置き場所と正解の決め方**: `data/test_images/extraction/` に20枚（学習済みクラスの物体のみ10枚、クラス外の物体のみ10枚。それぞれ背景色2色以上。AC-003-7）。正解マスクは作らず、AC-003-4 の目視判定（3人中2人以上）で合否を決め、`docs/reviews/acceptance_review.md` に記録する（AC-003-8）。
- **手動で確認すること**: カメラの起動・再試行（macOS のカメラ許可を含む）、AC-003-2 の目視判定、NFR-001（5秒以内）・NFR-002（30fps）・NFR-003（実機での確定時間）の計測、ウィンドウの拡大・縮小と全画面表示（NFR-004）、ホイールとトラックパッドの回転の向き（Windows と macOS の両方）、キーリピートでの移動。

## 8. 要求との対応表
| REQ / NFR | DES | 備考 |
|-----------|-----|------|
| REQ-001 2人交互のターン制対戦 | DES-011, DES-014, DES-016, DES-018 | 先攻の決定・交代は DES-011、流れは DES-014、表示は DES-016、演出は DES-018 |
| REQ-002 カメラによる物体の撮影 | DES-001, DES-002, DES-014, DES-016 | 再試行と状態の保持は DES-014 |
| REQ-003 背景除去と物体の輪郭抽出 | DES-002, DES-003, DES-004, DES-017 | FastSAM-s を主軸にし、YOLO と従来手法は補助と戻し（CR-003、D-13） |
| REQ-004 複数物体からの選択 | DES-004, DES-008, DES-014, DES-016 | サムネイルの縮尺は DES-008 |
| REQ-005 輪郭に基づくゲーム内オブジェクトの生成 | DES-005, DES-006, DES-007, DES-002 | 基準倍率の前提として撮影画像を正規化（DES-002） |
| REQ-006 落下前の位置・角度の調整と落下 | DES-012, DES-013, DES-014, DES-015, DES-016 | 操作は DES-012、スクロールは DES-013、座標換算は DES-015 |
| REQ-007 重力・衝突の2D物理演算 | DES-009 | 物理演算の停止・再開を含む |
| REQ-008 タワーの崩壊判定と勝敗表示 | DES-009, DES-014, DES-016, DES-018 | 判定は DES-009、勝敗の決定は DES-014、セーフ！・崩壊！の演出は DES-018 |
| REQ-009 対戦終了後の再対戦 | DES-011, DES-014, DES-016, DES-018 | 勝利数は DES-011、紙吹雪は DES-018 |
| NFR-001 物体抽出の処理時間 | DES-003, DES-017 | モデルは起動時に読み込む |
| NFR-002 描画・物理演算の滑らかさ | DES-005, DES-009, DES-016 | 頂点数の上限、固定時間刻み |
| NFR-003 判定確定までの時間 | DES-009, DES-010 | テスト用の配置ファイル |
| NFR-004 ゲーム画面の座標系と表示倍率 | DES-015, DES-016 | M4 以下はゲーム画面座標だけを扱う |

## 9. 設計判断の記録
| 論点 | 採用案 | 却下案 | 理由 |
|------|--------|--------|------|
| D-01 物理エンジン | pymunk（Chipmunk2D の Python 版）。人間の確認を経て採用が確定し、AGENTS.md の「使ってよいライブラリ」に追加した | 自作の物理演算 / Box2D（pybox2d） | 凸多角形の衝突・摩擦・休止（スリープ）機能を備え、Windows/macOS で pip から導入できる。自作は凹形状の安定した衝突の実装が難しい。pybox2d は新しい Python 向けの配布が不安定 |
| D-02 GUI ライブラリ | PyQt5 | pygame / tkinter | AGENTS.md の例にある。ホイールの回転量（angleDelta、1目盛り＝120）とキーリピートの判別（isAutoRepeat）、ウィンドウの拡大・縮小を標準で扱え、AC-006-11・AC-006-20・NFR-004 と相性がよい |
| D-03 ゲームの処理と画面の分離 | M4（ルール・状態）は PyQt5 に依存せず、M5 は描画と入力の中継だけを行う | 画面のクラスにルールを書く | M4 を自動テストでき、M5 の完成を待たずに開発できる |
| D-04 依存の注入 | `GameController` に `Camera`・`Extractor`・`world_factory`・`rng` をコンストラクタで渡す | `GameController` の中で生成する | テストで偽物に差し替えられるため |
| D-05 撮影画像の大きさ | 撮影直後に長辺 1280 ピクセルへ正規化する | カメラの解像度のまま扱う | 〈基準倍率〉（AC-005-4）は画像のピクセルを基準にするため、PC ごとにカメラの解像度が違うと同じ物でも大きさが変わってしまう |
| D-06 時間の扱い | すべての時間処理（制限時間・スクロール・静止判定・連続回転）を `tick(dt)` / `update(dt)` に渡す経過時間で進める | 各所で現在時刻を取得する | テストで時間を自由に進められ、結果が再現できる |
| D-07 床の長さ | 物理演算上の床は画面の左右の外側まで延ばし、表示は画面の幅全体とする | 床を画面の幅（0〜1280）だけにする | 画面の外へ飛んだ物体が床に触れずに落ち続けると、崩壊も静止も判定できず対戦が止まるため。AC-008-5（画面の幅全体にわたる床）も満たす |
| D-08 落下前のオブジェクトの初期位置と回転時の制限 | 初期位置は重心 x = 640（画面中央）・角度 0。回転で画面の端からはみ出す場合も、移動と同じく端に接する位置へ戻す | 前のターンの位置を引き継ぐ / 回転では制限しない | 要求仕様書に初期位置の定めがないため、最も単純な案とした。AC-006-8 の「画面内に収める」を回転時にも一貫させる |
| D-09 モデルの読み込み失敗 | エラーメッセージを表示してアプリを終了する（YOLO・FastSAM のどちらのモデルでも） | 従来手法だけで続ける | 従来手法だけで続けると AC-003-5 と異なる動作になるため。要求仕様書に定めがないので人間に確認する |
| D-10 ゲーム内オブジェクトの描画 | 切り抜き画像（BGRA）を形状と同じ倍率で描く | 単色の多角形で描く | 撮影した物がそのままゲームに出ること（US-02, US-05）が伝わるため。輪郭と切り抜き画像は同じマスクから作るので形は一致する |
| D-11 物理演算の時間刻み | 固定時間刻み 1/120 秒で、`step(dt)` の中で必要な回数だけ進める | 描画のフレーム時間をそのまま使う | フレームレートが下がっても物理の挙動（すり抜け・静止判定）が変わらないため |
| D-12 「重心」の定義 | 本書の「重心」は、多角形の面としての重心（面積で重み付けした重心）とする。`PieceShape.vertices` の原点、`Pose` の (x, y)、回転の中心（AC-006-2）、落下開始の高さ（AC-006-7）はすべてこの重心を指す | 頂点の座標の平均 | 物理演算（M3）が回転の中心・位置に使う重心と一致させるため。頂点の平均は、輪郭の点が辺の上で偏って並ぶと実際の形の中心からずれる |
| D-13 物体抽出の主軸（CR-003） | FastSAM-s を主軸にし、AC-003-9 の後処理で不要な候補を除く。YOLO は手の除去と破片の統合の補助と戻しに、従来手法は戻しに使う。`fastsam_model_path=None` では CR-003 より前の動作のまま | YOLO を優先し、なければ従来手法（これまで）／ YOLO と従来手法を常に併用（A 案）／ FastSAM-s のみ（B 案） | T-104 の検証（元の20枚＋追加10枚、物体36個）で、検出はこれまで 28・A 案 31・B 案 34 に対し 36、不要な候補はそれぞれ 10・36・38 に対し 1 だった。今のマスクの復元処理をそのまま使え、実行時に新しいライブラリが要らない。YOLO と従来手法の実装とテストを残せる |
| D-14 積み上げの安定化（CR-004） | 繰り返し回数を 50 にし、接触しているオブジェクトだけ速度・角速度を減衰させる（1秒あたり 0.2 を残す。空中では減衰させない）。値は `world.py` の定数とする | 実際に効く摩擦を 0.7 にする（各形状に √0.7） / 繰り返し回数だけを増やす / 全体の減衰（`Space.damping`） / 一定時間で静止とみなす（C。試遊の後で決める） | T-105・T-110 の検証で、摩擦は効果がなく、繰り返し回数 50 だけでは T-045 の配置 (4) が10秒以内に確定せず、全体の減衰は空中の落下を遅くして AC-007-1 を満たさなかった。組み合わせで止まらない手番が 600 手番で 0 回になり、既存のテストもすべて通った |

## 10. 変更履歴
| バージョン | 日付 | 変更内容 |
|------------|------|----------|
| v0.1 | 2026-11-30 | 初版。5モジュール（vision / shape / physics / game / ui）への分割、公開インタフェース DES-001〜017、状態遷移、エラー処理、テスト方針、要求との対応表、設計判断 D-01〜11 を作成 |
| v0.2 | 2026-12-02 | DES-013 に `piece_bottom_offset` の定義（重心から下端までの距離、下向きが正）と余白の式を追加 |
| v0.3 | 2026-12-06 | 「重心」を多角形の面としての重心と定義（D-12 を追加）。3.3 の `PieceShape.vertices` と DES-007 の手順5に明記 |
| v0.4 | 2026-12-06 | 3.3 の `PieceShape.centroid_in_cutout` と DES-007 の手順5に、切り抜き画像の左上を原点とした重心の位置（px）であることを明記。輪郭との重なりの誤差は 1px + 0.5×scale |
| v0.5 | 2026-12-07 | M3 の実装に合わせて更新。2章の M3 のファイルに `src/physics/layout.py`、依存してよいものに Python 標準ライブラリ（json, math, numbers など）を追加。DES-010 に、JSON の頂点から作る `PieceShape` のほかの項目（area・length は M3 で計算、scale = 1.0、cutout は空の画像 (1, 1, 4)、centroid_in_cutout = (0.0, 0.0)）を追記。D-01（pymunk）の採用が確定したことを反映し、冒頭の前提と2章の「要確認」も合わせて直した。DES-010 の例外にファイルが存在しない場合の `FileNotFoundError` を追記。DES-009 に `Pose`・`PhysicsConfig` を `src/physics/world.py` で定義することを追記 |
| v0.6 | 2026-12-08 | CR-001 を反映（requirements.md v1.1 に対応）。3.3 の `GameView` に `placed_players` を追加し、DES-014 に追記。DES-018 `EffectTracker`（`src/ui/effects.py`）を追加し、DES-016 の描画にプレイヤーの色・ターンプレイヤーの表示・外周の枠・オブジェクトの縁・残り時間の拡大縮小を追記。2章の M5 のファイルと責務、7章の M5 の単体テスト、8章の対応表を更新 |
| v0.7 | 2026-12-08 | CR-002 を反映（requirements.md v1.2 に対応）。3.3 の `SizeParams` の注記を〈基準倍率〉から config の値（0.15・2500〜20000px²・50〜180px）に変え、3.4 に `SIZE_PARAMS` の行を分けて値を書いた。3.4 の冒頭の「試遊で決める値」から TBD-27 を除いた |
| v0.8 | 2026-12-08 | CR-003 を反映（requirements.md v1.4 に対応）。2章の M1 の責務と依存に FastSAM-s を追加。3.3 の `Candidate.source`・`ExtractionResult.method` に `"fastsam"` を追加し、`FastSamParams` を追加。3.4 に `FASTSAM_MODEL_PATH`・`FASTSAM_PARAMS` を追加。DES-003 を FastSAM-s を主軸にした手順に書き換え（`fastsam_model_path=None` ではこれまでの動作）、担当者を記入。DES-017・6章・7章・8章・D-09 を更新し、D-13 を追加 |
| v0.9 | 2026-12-08 | CR-004 を反映（requirements.md v1.5 に対応）。DES-009 の事後条件に、各形状に `friction`・`elasticity` をそのまま設定すること（実際に効く値は積）、繰り返し回数 50、接触しているオブジェクトだけの減衰（1秒あたり 0.2 を残す。空中では減衰させない）、その値を `world.py` の定数 `SOLVER_ITERATIONS`・`CONTACT_DAMPING` とすることを追記。3.3 の `PhysicsConfig.friction` の注記に実際に効く値を追記。9章に D-14 を追加 |
| v1.0 | 2026-12-15 | CR-005 を反映（requirements.md v1.6 に対応）。DES-003 の FastSAM の手順に、手・顔を物体から切り離して候補に加える手順3（`_separate_people`、`PERSON_CUT_DILATE`）を追加し、対応REQ に AC-003-11 を追加 |
| v1.1 | 2026-12-15 | CR-005 の追加修正を反映（requirements.md v1.7 に対応）。DES-003 の FastSAM の手順3に、手・顔の領域を含む大きな領域を分ける `_split_containers` を追記 |
| v1.2 | 2026-12-15 | CR-005 の追加修正を反映（requirements.md v1.8 に対応）。DES-003 の手順3の `_split_containers` を、大きな領域を除くだけ（残りは候補にしない）に変更 |
| v1.3 | 2026-12-15 | CR-005 の追加修正を反映（requirements.md v1.9 に対応）。DES-003 の手順3に `PART_COVER_RATIO`（0.6）を追記 |
| v1.4 | 2026-12-15 | CR-005 の追加修正を取り消し（requirements.md v1.10 に対応）。DES-003 の手順3から `_split_containers`・`PART_COVER_RATIO` の記述を除き、v1.0 の内容に戻した |
| v1.5 | 2026-12-16 | アプリ名を「Pictower」にした（requirements.md v1.11、TBD-22 に対応） |
