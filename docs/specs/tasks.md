# タスクリスト: Pictower

- バージョン: v1.9
- 対応: requirements.md v1.1 / design.md v0.6

## 記入ルール
- 1タスクは30分以内で終わり、テストで完了を確認できる大きさにする
- テストを書くタスクを先に、実装するタスクを後に置く
- 1タスク = 1ブランチ = 1PR
- 完了（PR がマージされた）したら [ ] を [x] にする

## 並べ方と前提
- 依存関係の順に並べる: 共通の準備 → M1 vision → M2 shape → M3 physics → M4 game → M5 ui → 統合と確認。各タスクの「前提」に、先に終わっている必要があるタスクを書く。前提が満たされていれば、モジュールをまたいで並行に進めてよい。
- 「（テスト）」のタスクでは、テストを書いて**失敗することを確認する**まで行う。「（実装）」のタスクで、そのテストを通す。
- テスト関数名と docstring には対応する REQ / NFR の ID を含める（design.md 7章。例: `test_req_005_decimate_keeps_order_when_over_300`）。
- テストの実行コマンド: `python -m unittest discover -s tests -v`（design.md 7章）。
- 共通のデータ型（design.md 3.3）は、そのデータ型を「作る」モジュールのファイルに置く（仮。design.md には置き場所の定めがないため、人間の確認が必要）。
- **M3 は D-01（pymunk の採用）の確認が済むまで実装タスク（T-033 以降の実装）を始めない**。テストタスクは先に書いてよい。
- 各タスクの「担当モジュール」は design.md 2章のモジュール（M1〜M5）を表す。そのモジュールの担当者が行う。共通・統合のタスクは個別に書いた。担当者（氏名）はチームで決めて記入する。ブランチ名は docs/team_rules.md の `<タスクID>-<短い説明>` に従う。

## 担当者別タスク

### 0. 共通の準備

- [x] T-001 ディレクトリとパッケージの骨組み
  - 担当者: 伊藤優希
  - 担当モジュール: 共通（誰か1人。全モジュールの土台のため最初に行う）
  - ブランチ: T-001-skeleton
  - 対応: — / DES 全体（design.md 2章のファイル構成）
  - 前提: なし
  - 完了条件: `src/vision`、`src/shape`、`src/physics`、`src/game`、`src/ui`、`tests` があり、それぞれ `__init__.py` を持つ。`python -m unittest discover -s tests -v` がエラーなく実行できる（テスト0件で成功）
  - 確認方法: 自動テスト（テスト0件の実行）
  - ファイル: `src/__init__.py`、`src/*/__init__.py`、`tests/__init__.py`

- [x] T-002 YOLOv8n-seg の ONNX ファイルの作成と配置
  - 担当者: 中嶋亮介（開発者1人。TBD-40）
  - 担当モジュール: M1 vision（モデルを使うのは M1 の Extractor）
  - ブランチ: T-002-yolo-model
  - 対応: REQ-003（備考、AC-003-5）/ DES-003
  - 前提: なし。開発時の ultralytics の使用について人間の確認を得ていること（TBD-40）
  - 完了条件: `models/yolov8n-seg.onnx` がリポジトリにあり、`cv2.dnn.readNetFromONNX` で読み込める。変換に使った手順と ultralytics のバージョンを PR の説明に書く
  - 確認方法: 手動テスト（読み込みの確認）
  - ファイル: `models/yolov8n-seg.onnx`

- [x] T-003 物体抽出のテスト画像20枚の撮影と配置
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision（M1 のテストで使う。撮影は全員で分担してよい）
  - ブランチ: T-003-test-images
  - 対応: REQ-003（AC-003-7）/ DES-003（7章 テスト画像）
  - 前提: なし
  - 完了条件: `data/test_images/extraction/` に20枚ある。学習済みクラスの物体のみの画像10枚と、クラス外の物体のみの画像10枚で、それぞれに2色以上の背景色を含む。ファイル名でクラス内・クラス外が分かる（例: `in_01.jpg`、`out_01.jpg`）。内訳を PR の説明に表で書く
  - 確認方法: 手動テスト（レビュー者が枚数・内訳・背景色を確認する）
  - ファイル: `data/test_images/extraction/*`

### M1 vision（担当: 中嶋亮介）

- [x] T-004 （テスト）Candidate・ExtractionResult のデータ型
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-004-test-vision-types
  - 対応: REQ-003 / DES-003（3.3 Candidate, ExtractionResult）
  - 前提: T-001
  - 完了条件: `Candidate` を3.3のフィールド（mask, contour, cutout, bbox, source, score）で、`ExtractionResult` を（candidates, method）で作れることを確認するテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-005 （実装）Candidate・ExtractionResult のデータ型
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-005-vision-types
  - 対応: REQ-003 / DES-003
  - 前提: T-004
  - 完了条件: T-004 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-006 （テスト）撮影画像の正規化 normalize_capture
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-006-test-normalize
  - 対応: REQ-003, REQ-005（AC-005-4 の前提）/ DES-002
  - 前提: T-001
  - 完了条件: 横長・縦長・正方形の画像（例: 640×480、480×640、2000×2000）で、出力の長辺が1280になること、縦横比が保たれること（誤差1px以内）、BGR `uint8` (H, W, 3) であること、形式の違う入力（2次元、float）で `ValueError` になることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-007 （実装）撮影画像の正規化 normalize_capture
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-007-normalize
  - 対応: REQ-003, REQ-005 / DES-002
  - 前提: T-006
  - 完了条件: T-006 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-008 （テスト）切り抜き画像の作成 make_cutout
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-008-test-cutout
  - 対応: REQ-003（AC-003-1）、REQ-004（AC-004-1）/ DES-004
  - 前提: T-001
  - 完了条件: 単色の画像に長方形のマスクを置いたとき、bbox がマスクの外接長方形と一致すること、出力が BGRA で大きさが bbox と一致すること、マスク外のアルファが0・マスク内が255であること、画像とマスクの大きさが違う場合とマスクが空の場合に `ValueError` になることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-009 （実装）切り抜き画像の作成 make_cutout
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-009-cutout
  - 対応: REQ-003, REQ-004 / DES-004
  - 前提: T-008
  - 完了条件: T-008 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-010 （テスト）Extractor のモデル読み込みと ModelLoadError
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-010-test-model-load
  - 対応: REQ-003（AC-003-5）/ DES-003、6章（モデルの読み込み失敗）
  - 前提: T-002, T-005
  - 完了条件: 存在しないパスを渡すと `ModelLoadError` が送出されること、`models/yolov8n-seg.onnx` を渡すと例外なく作れることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-011 （実装）Extractor のモデル読み込みと ModelLoadError
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-011-model-load
  - 対応: REQ-003 / DES-003
  - 前提: T-010
  - 完了条件: T-010 のテストが通る。`extract_candidates` は未実装（`NotImplementedError`）でよい
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-012 （テスト）従来手法による抽出と「検出なし」
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-012-test-classic
  - 対応: REQ-003（AC-003-6, AC-003-3）/ DES-003（手順2・3）
  - 前提: T-011
  - 完了条件: 単色の背景に、学習済みクラスに当たらない単純な図形（円・L字形など）を描いた合成画像（背景色は2色以上）について、次のテストがあり、失敗する。(1) `method == "classic"` で、図形の数と候補の数が一致する。(2) 画像の面積の1%未満の図形は候補にならず、1%以上の図形は候補になる。(3) 各候補の `contour` が3点以上、`mask` が画像と同じ大きさ、`score == 1.0`、`source == "classic"`。(4) 図形のない単色の画像で `method == "none"` かつ候補が0個
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-013 （実装）従来手法による抽出と「検出なし」
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-013-classic
  - 対応: REQ-003（AC-003-6, AC-003-3）/ DES-003
  - 前提: T-012, T-009
  - 完了条件: T-012 のテストが通る（YOLO の経路は、まだ常に「検出なし」として扱ってよい）
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-014 （テスト）YOLO による抽出と優先順位
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-014-test-yolo
  - 対応: REQ-003（AC-003-5, AC-003-1）/ DES-003（手順1）
  - 前提: T-003, T-013
  - 完了条件: `data/test_images/extraction/` のクラス内の画像10枚について、例外なく結果が返ること、`method == "yolo"` の場合はすべての候補が `source == "yolo"` かつ `score >= 0.5` で、`source == "classic"` の候補が混ざらないこと、各候補の `contour` が3点以上・`cutout` が BGRA であることのテストがある。全20枚で例外が出ないことのテストがある。テストは失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-015 （実装）YOLO の推論（入力の前処理と検出結果の読み出し）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-015-yolo-infer
  - 対応: REQ-003（AC-003-5）/ DES-003
  - 前提: T-014
  - 完了条件: 内部関数で、画像から「信頼度 0.5 以上の検出の一覧（箱・信頼度・マスク係数）」を得られる。クラス内の画像1枚で検出が1つ以上得られることを確認するテストを追加し、通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`、`tests/test_vision.py`

- [x] T-016 （実装）YOLO のマスクの復元と Candidate の作成、抽出の順序
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-016-yolo-mask
  - 対応: REQ-003（AC-003-5, AC-003-6, AC-003-3）/ DES-003
  - 前提: T-015
  - 完了条件: 検出のマスクを撮影画像の大きさに戻し、外側の輪郭1本と切り抜き画像（`make_cutout`）を持つ `Candidate` を作る。YOLO の候補が1つ以上あれば YOLO の結果のみ、なければ従来手法、どちらも0個なら `"none"` を返す。T-012・T-014 のテストがすべて通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-017 （テスト）Camera の失敗時の動作
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-017-test-camera
  - 対応: REQ-002（AC-002-4, AC-002-7）/ DES-001
  - 前提: T-001
  - 完了条件: 存在しないデバイス番号（例: 99）で `open()` が例外を出さずに False を返すこと、`read()` が None を返すこと、`open()` を2回呼んでも例外が出ないこと、`close()` の後に `is_opened()` が False になることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-018 （実装）Camera（PR #49。macOS の手動確認は PR #49 に記録。Windows でも `open()` でカメラを起動できたことを 2026-12-08 に中嶋亮介が確認した（口頭の報告。`read()` の画像の大きさは記録していない））
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-018-camera
  - 対応: REQ-002（AC-002-1, AC-002-4, AC-002-7）/ DES-001
  - 前提: T-017
  - 完了条件: T-017 のテストが通る。内蔵カメラのある PC で `open()` が True、`read()` が BGR (H, W, 3) を返すことを手動で確認し、結果を PR に書く（Windows・macOS それぞれ1台）
  - 確認方法: 自動テスト / 手動テスト
  - ファイル: `src/vision/camera.py`

### M2 shape（担当: 中嶋亮介）

- [x] T-019 （テスト）SizeParams・PieceShape のデータ型
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-019-test-shape-types
  - 対応: REQ-005 / DES-007（3.3 SizeParams, PieceShape）
  - 前提: T-001
  - 完了条件: `SizeParams` の `max_vertices` の既定値が300であること、`PieceShape` を3.3のフィールドで作れることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-020 （実装）SizeParams・PieceShape のデータ型
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-020-shape-types
  - 対応: REQ-005 / DES-007
  - 前提: T-019
  - 完了条件: T-019 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/shape/piece_shape.py`

- [x] T-021 （テスト）頂点の間引き decimate_contour
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-021-test-decimate
  - 対応: REQ-005（AC-005-2, AC-005-11）/ DES-005
  - 前提: T-001
  - 完了条件: 次のテストがあり、失敗する。(1) 点数 3・300 の点列はすべての点が順序どおりに返る（AC-005-2）。(2) 点数 301・1000 の点列は 300 点になり、k 番目が ⌊k×N/300⌋ 番目の点と一致し、順序が保たれる（AC-005-11）。(3) 凹んだ点列（L字形）で、凹みの頂点が残る（凸包化しない）。(4) 点数 2 で `ValueError`
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-022 （実装）頂点の間引き decimate_contour
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-022-decimate
  - 対応: REQ-005 / DES-005
  - 前提: T-021
  - 完了条件: T-021 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/shape/piece_shape.py`

- [x] T-023 （テスト）面積と長さ polygon_area・max_length
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-023-test-area-length
  - 対応: REQ-005（AC-005-6, AC-005-7, AC-005-10）/ DES-006
  - 前提: T-001
  - 完了条件: 手計算できる図形で、正方形（一辺10: 面積100・長さ 10√2）、長方形、L字形（凹形状）の面積と長さが一致すること（誤差1e-6）、頂点の向き（時計回り・反時計回り）で面積が変わらないこと、長さが回転（例: 30度）で変わらないこと、点数2で `ValueError` になることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-024 （実装）面積と長さ polygon_area・max_length
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-024-area-length
  - 対応: REQ-005 / DES-006
  - 前提: T-023
  - 完了条件: T-023 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/shape/piece_shape.py`

- [x] T-025 （テスト）ゲーム内形状の生成 1: 基準倍率と面積の制限
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-025-test-build-area
  - 対応: REQ-005（AC-005-4, AC-005-5, AC-005-6, AC-005-10, AC-005-2）/ DES-007（手順1〜3）
  - 前提: T-005, T-020, T-022, T-024
  - 完了条件: 正方形・長方形の輪郭を持つ `Candidate` で、次のテストがあり、失敗する。(1) 面積・長さが範囲内なら、頂点が輪郭×`base_scale`（重心の平行移動のみの差）になり、`scale == base_scale`（AC-005-4）。(2) 面積が下限未満なら面積が下限に、上限超なら上限に等しくなる（誤差1e-6、AC-005-6）。(3) 拡大・縮小の前後で縦横比が変わらない（AC-005-5）。(4) `area`・`length` が px 単位の値（頂点から計算した値と一致、AC-005-10）。(5) 点数300以下の輪郭は頂点数が変わらない（AC-005-2）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-026 （テスト）ゲーム内形状の生成 2: 長さの制限・優先順位・凹形状・重心
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-026-test-build-length
  - 対応: REQ-005（AC-005-7, AC-005-8, AC-005-9, AC-005-3, AC-005-11）/ DES-007（手順1, 4, 5）
  - 前提: T-025
  - 完了条件: 次のテストがあり、失敗する。(1) 長さが下限未満・上限超のとき、長さが下限・上限に等しくなる（AC-005-7）。(2) 細長い長方形（例: 10×200）で面積を下限まで拡大すると長さが上限を超える場合、長さは上限に等しく、面積は下限未満でよい（AC-005-8）。(3) どの入力でも `length_min ≤ length ≤ length_max`。(4) L字形の凹みの頂点が残る（AC-005-9）。(5) 頂点列の重心（多角形の面としての重心。頂点の座標の平均ではない。design.md D-12）が原点（誤差1e-6）。辺の上で点が偏って並ぶ輪郭でも成り立つ。(6) 同じ物体を想定した縦横の異なる2つの輪郭（例: 100×50 と 50×100 の長方形、正方形と長方形）から、異なる頂点列ができる（AC-005-3）。(7) 点数1000の輪郭で頂点数が300（AC-005-11）。(8) `cutout` の大きさが元の切り抜き画像×最終倍率（誤差1px）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-027 （実装）ゲーム内形状の生成 build_piece_shape
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-027-build-piece-shape
  - 対応: REQ-005（AC-005-1〜AC-005-11）/ DES-007
  - 前提: T-026
  - 完了条件: T-025・T-026 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/shape/piece_shape.py`

- [x] T-028 （テスト）サムネイル make_thumbnail
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-028-test-thumbnail
  - 対応: REQ-004（AC-004-1, AC-004-5）/ DES-008
  - 前提: T-027
  - 完了条件: 大きさの異なる2つの `PieceShape`（例: 一辺100px と 200px の正方形）で、サムネイルが BGRA であること、サムネイルの幅・高さの比がゲーム内形状の大きさの比と一致すること（誤差1px）、サムネイルの大きさが形状の外接長方形の px と一致することのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_shape.py`

- [x] T-029 （実装）サムネイル make_thumbnail
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: T-029-thumbnail
  - 対応: REQ-004 / DES-008
  - 前提: T-028
  - 完了条件: T-028 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/shape/piece_shape.py`

### M3 physics（担当: 本田　）

- [x] T-030 （テスト）Pose・PhysicsConfig のデータ型
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-030-test-physics-types
  - 対応: REQ-007, REQ-008 / DES-009（3.3 Pose, PhysicsConfig）
  - 前提: T-001
  - 完了条件: `PhysicsConfig` の既定値が3.3のとおり（gravity 900.0、density 1.0、friction 0.7、elasticity 0.1、settle_speed 2.0、settle_angular_speed_deg 1.0、settle_duration 2.0、floor_y 700.0、base_rect (390, 550, 500, 150)、step_dt 1/120）であること、`Pose` を (x, y, angle_deg) で作れることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-031 （実装）Pose・PhysicsConfig のデータ型
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-031-physics-types
  - 対応: REQ-007, REQ-008 / DES-009
  - 前提: T-030
  - 完了条件: T-030 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-032 （テスト）重力・土台・床・オブジェクトの追加
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-032-test-world-basic
  - 対応: REQ-007（AC-007-1）、REQ-008（AC-008-5, AC-008-11）、REQ-006（AC-006-3）/ DES-009, D-07, D-11
  - 前提: T-020, T-031
  - 完了条件: 次のテストがあり、失敗する。(1) 空中に置いた正方形を `step` で t 秒進めたとき、落下距離が ½×900×t²（衝突前、誤差5%以内）（AC-007-1）。(2) 土台（x 390〜890、上面 y 550）の上に落とした正方形が土台の上面で止まる（AC-008-11）。(3) 土台の外（x = 100、および x = 1200 と画面外 x = −200）に落とした正方形が床（y 700）まで落ちて止まる（AC-008-5, D-07）。(4) `add_piece` する前は何も動かない（世界にオブジェクトがない。AC-006-3）。(5) 頂点数2の形状の `add_piece` で `ValueError`。(6) `step(1/30)` と `step(1/120)` ×4 で結果が一致する（D-11）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-033 （実装）重力・土台・床・オブジェクトの追加
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-033-world-basic
  - 対応: REQ-007, REQ-008 / DES-009
  - 前提: T-032、D-01 の確認済み
  - 完了条件: T-032 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-034 （テスト）凹形状の衝突・押されたオブジェクトの移動・質量と材質
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-034-test-collision
  - 対応: REQ-005（AC-005-9）、REQ-007（AC-007-2, AC-007-3, AC-007-4, AC-007-5）/ DES-009
  - 前提: T-033
  - 完了条件: 次のテストがあり、失敗する。(1) U字形を土台に置き、凹みの真上から小さな正方形を落とすと、正方形が凹みの中（凸包の内側かつ U字形の外側）で止まる（AC-005-9）。(2) 2つのオブジェクトを重ねて落としても、静止後に多角形どうしが重ならない（重なり面積が1px²未満、AC-007-2）。(3) 積まれたオブジェクトの横から別のオブジェクトをぶつけると、積まれたオブジェクトの位置が変わる（AC-007-3）。(4) 各オブジェクトの質量÷面積が 1.0（誤差1e-6）で、任意の2つで等しい（AC-007-4）。(5) 全オブジェクトと土台の摩擦係数が 0.7、反発係数が 0.1（AC-007-5）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-035 （実装）凸多角形への分解と質量・材質の設定
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-035-collision
  - 対応: REQ-005（AC-005-9）、REQ-007（AC-007-2〜AC-007-5）/ DES-009
  - 前提: T-034
  - 完了条件: T-034 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-036 （テスト）床との接触の判定
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-036-test-floor-contact
  - 対応: REQ-008（AC-008-1, AC-008-6）/ DES-009（has_floor_contact）
  - 前提: T-033
  - 完了条件: 次のテストがあり、失敗する。(1) 土台の上で止まった正方形だけのとき False。(2) 土台の外に落とした正方形が床に触れたら True（そのターンに落としたオブジェクトも対象、AC-008-1）。(3) 積まれたオブジェクトが押し出されて床に触れたら True。(4) `add_piece` していない（落下前の）形状は判定の対象外で、False のまま（AC-008-6）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-037 （実装）床との接触の判定
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-037-floor-contact
  - 対応: REQ-008 / DES-009
  - 前提: T-036
  - 完了条件: T-036 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-038 （テスト）静止の判定と休止
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-038-test-settle
  - 対応: REQ-008（AC-008-2, AC-008-7）、REQ-007（AC-007-7）/ DES-009（is_settled）
  - 前提: T-033
  - 完了条件: 次のテストがあり、失敗する。(1) 土台の上で止まった正方形について、速度 ≤ 2px/秒・角速度 ≤ 1度/秒の状態が2秒続く前は False、続いた後は True（AC-008-2）。(2) 継続時間が1.5秒の時点で別のオブジェクトをぶつけて閾値を超えさせると、そこから2秒経つまで False（計時のやり直し、AC-008-7）。(3) 休止（スリープ）機能が有効になっている（AC-007-7）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-039 （実装）静止の判定と休止
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-039-settle
  - 対応: REQ-008, REQ-007 / DES-009
  - 前提: T-038
  - 完了条件: T-038 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-040 （テスト）物理演算の停止・再開と、位置・高さ・全消去
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-040-test-freeze
  - 対応: REQ-007（AC-007-6）、REQ-006（AC-006-9 の前提）、REQ-009（AC-009-1）/ DES-009（freeze, resume, poses, tower_top_y, clear）
  - 前提: T-033
  - 完了条件: 次のテストがあり、失敗する。(1) `freeze` 中に `step` を何回呼んでも `poses()` が変わらない（AC-007-6）。(2) 動いているオブジェクトを `freeze` → `resume` すると、全オブジェクトの速度・角速度が0になってから再開する（AC-007-6）。(3) `poses()` が `add_piece` で返した ID ごとの位置・角度を返す。(4) `tower_top_y()` が、オブジェクトがなければ 550、高さ100の正方形を土台に載せたら 450（誤差1px）。(5) `clear()` の後は `poses()` が空で、土台・床は残る（新しく落とした正方形が土台で止まる）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-041 （実装）物理演算の停止・再開と、位置・高さ・全消去
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-041-freeze
  - 対応: REQ-007, REQ-006, REQ-009 / DES-009
  - 前提: T-040
  - 完了条件: T-040 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

- [x] T-042 （テスト）テスト用の配置ファイルの読み込み load_layout
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-042-test-layout
  - 対応: NFR-003 / DES-010
  - 前提: T-020, T-031
  - 完了条件: DES-010 の JSON 形式の小さな配置（2個）を読み、`list[tuple[PieceShape, Pose]]` が返り、最後の要素が落とすオブジェクトであること、頂点数2のオブジェクトや `pieces` のない JSON で `ValueError` になることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-043 （実装）テスト用の配置ファイルの読み込み load_layout
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-043-layout
  - 対応: NFR-003 / DES-010
  - 前提: T-042
  - 完了条件: T-042 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/physics/layout.py`

- [x] T-044 テスト用の配置ファイル5種類の作成
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-044-layout-files
  - 対応: NFR-003（NFR-003-1 の (1)〜(5)）/ DES-010
  - 前提: T-043
  - 完了条件: `tests/data/layouts/` に5ファイルがあり、それぞれ NFR-003-1 の (1) 1個、(2) 10個＋1個、(3) 頂点数300の30個＋1個、(4) 長さが幅の10倍以上の長方形を縦向き、(5) L字形・U字形を凹みにはまり合う位置、に当たる。5ファイルすべてが `load_layout` で読めることを確認するテストを追加し、通る
  - 確認方法: 自動テスト
  - ファイル: `tests/data/layouts/*.json`、`tests/test_physics.py`

- [x] T-045 （テスト）判定確定までの時間（シミュレーション時間）
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-045-test-nfr003
  - 対応: NFR-003（NFR-003-1）、NFR-002（NFR-002-1 の条件）、REQ-007（AC-007-7）/ DES-009, DES-010
  - 前提: T-035, T-037, T-039, T-044
  - 完了条件: 5種類の配置それぞれで、積まれた状態を作り最後の1個を `add_piece` し、`step(1/60)` を繰り返したとき、床との接触がなければ10秒（シミュレーション時間）以内に `is_settled()` が True になることのテストがある。テストを実行し、結果（通る・失敗する配置）を PR に書く
  - 確認方法: 自動テスト
  - ファイル: `tests/test_physics.py`

- [x] T-046 （実装）判定確定までの時間を満たすための調整（調整不要（T-045 のテストが今の実装で通ったため））
  - 担当者: 本田
  - 担当モジュール: M3 physics
  - ブランチ: T-046-nfr003-tune
  - 対応: NFR-003、REQ-007（AC-007-7）/ DES-009
  - 前提: T-045
  - 完了条件: T-045 のテストが通る。調整した値（休止の閾値・減衰など）を PR に書く。要求仕様書の値（AC-008-2 など）を変える必要がある場合は、コードを変えずに人間に報告する
  - 確認方法: 自動テスト
  - ファイル: `src/physics/world.py`

### M4 game（担当: 伊藤優希）

- [x] T-047 （テスト）定数 config
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-047-test-config
  - 対応: NFR-004（NFR-004-1）、REQ-006（AC-006-7, AC-006-9, AC-006-13, AC-006-24, AC-006-27）、REQ-003（AC-003-5, AC-003-6）、REQ-005（AC-005-11）/ design.md 3.4
  - 前提: T-001
  - 完了条件: 3.4 の各定数（`SCREEN_W`=1280、`SCREEN_H`=720、`DROP_CENTROID_SCREEN_Y`=80、`MIN_GAP`=150、`SCROLL_SECONDS`=0.5、`TIME_LIMIT_SECONDS`=30、`WARNING_SECONDS`=5、`WHEEL_UNIT`=120、`YOLO_SCORE_MIN`=0.5、`CLASSIC_MIN_AREA_RATIO`=0.01、`MAX_VERTICES`=300、`MODEL_PATH`、`CAPTURE_LONG_SIDE`=1280）の値と、`KEY_MOVE_PX`・`ROTATE_SPEED_DEG`・`WHEEL_DEG_PER_NOTCH` が正の数であることのテストがあり、失敗する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_config.py`

- [x] T-048 （実装）定数 config
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-048-config
  - 対応: design.md 3.4
  - 前提: T-047, T-020, T-031
  - 完了条件: T-047 のテストが通る。仮の値（TBD-27・30・32）にはコメントで「仮」と TBD 番号が書かれている。`SizeParams`・`PhysicsConfig` の値を持つ
  - 確認方法: 自動テスト
  - ファイル: `src/game/config.py`

- [x] T-049 （テスト）ターンと勝利数 TurnManager
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-049-test-turn
  - 対応: REQ-001（AC-001-1, AC-001-2, AC-001-4）、REQ-009（AC-009-3, AC-009-4, AC-009-5, AC-009-6）/ DES-011
  - 前提: T-001
  - 完了条件: 次のテストがあり、失敗する。(1) `random.Random(固定値)` を渡すと `start_match()` の先攻が `rng.choice([1, 2])` と同じ値になり、`turn_player` がその値（AC-001-1, AC-001-4）。(2) 前回の勝敗・先攻を変えても、同じ乱数の状態なら同じ先攻になる（AC-001-4）。(3) `next_turn()` で 1↔2 が交代する（AC-001-2）。(4) 作成直後の `wins` が (0, 0)（AC-009-3）。(5) `finish(1)` で勝者2の勝利数だけが1増える（AC-009-4）。(6) `start_match()` で `wins` が0に戻らない（AC-009-5）。(7) `finish(3)` で `ValueError`。(8) 一連の操作でファイルが作られない（一時ディレクトリで確認、AC-009-6）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_turn.py`

- [x] T-050 （実装）ターンと勝利数 TurnManager
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-050-turn
  - 対応: REQ-001, REQ-009 / DES-011
  - 前提: T-049
  - 完了条件: T-049 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/turn.py`

- [x] T-051 （テスト）AimController 1: 初期位置・ドラッグ・移動の範囲
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-051-test-aim-drag
  - 対応: REQ-006（AC-006-1, AC-006-17, AC-006-7, AC-006-8, AC-006-19）/ DES-012, D-08
  - 前提: T-020, T-031, T-048
  - 完了条件: 幅100px の正方形で、次のテストがあり、失敗する。(1) 作成直後の `pose()` が x = 640、角度0、y = `drop_y`（D-08, AC-006-7）。(2) 輪郭の内側の `drag_start` が True、外側が False（AC-006-17）。(3) ドラッグで x が +50、y が +80 動いたとき、x だけ +50 動き、y は `drop_y` のまま（AC-006-1, AC-006-7）。(4) 外側から始めたドラッグ・`drag_start` なしの `drag_move` では動かない（AC-006-17）。(5) `drag_end` の後の `drag_move` では動かない。(6) 右端・左端を超える位置へのドラッグで、オブジェクトの端が x = 1280・0 に接する位置で止まる（AC-006-8）。(7) `drag_start`・`drag_end` だけでは `update` が True を返さない（クリックで落下しない、AC-006-19）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_aim.py`

- [x] T-052 （実装）AimController 1: 初期位置・ドラッグ・移動の範囲
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-052-aim-drag
  - 対応: REQ-006 / DES-012
  - 前提: T-051
  - 完了条件: T-051 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/aim.py`

- [x] T-053 （テスト）AimController 2: キーによる移動
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-053-test-aim-key
  - 対応: REQ-006（AC-006-5, AC-006-6, AC-006-8, AC-006-18, AC-006-20, AC-006-22）/ DES-012
  - 前提: T-052
  - 完了条件: 次のテストがあり、失敗する。(1) `key_move(+1, False)` で x が `KEY_MOVE_PX` だけ増え、`key_move(-1, False)` で減る（AC-006-5, AC-006-18）。(2) `is_repeat=True` でも1回分動く（AC-006-20）。(3) ドラッグで動かした後のキー移動が、移動後の位置を起点にする（逆の順も同じ、AC-006-6）。(4) ドラッグ中の `key_move`（リピートを含む）では動かない（AC-006-22）。(5) 端でのキー移動は端に接する位置で止まる（AC-006-8）。(6) direction が 0・2 で `ValueError`
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_aim.py`

- [x] T-054 （実装）AimController 2: キーによる移動
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-054-aim-key
  - 対応: REQ-006 / DES-012
  - 前提: T-053
  - 完了条件: T-053 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/aim.py`

- [x] T-055 （テスト）AimController 3: ホイールとキーによる回転
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-055-test-aim-rotate
  - 対応: REQ-006（AC-006-2, AC-006-11, AC-006-12, AC-006-21, AC-006-22, AC-006-25, AC-006-26, AC-006-8）/ DES-012, D-08
  - 前提: T-052
  - 完了条件: 次のテストがあり、失敗する。(1) `wheel(120)` で角度が +`WHEEL_DEG_PER_NOTCH`（右回り）、`wheel(-120)` で −（AC-006-11, AC-006-26）。(2) `wheel(60)` で半分の角度（AC-006-11）。(3) `wheel(60)` を2回と `wheel(120)` を1回で同じ角度（イベントの回数によらない、AC-006-25）。(4) `rotate_key(+1, pressed=True)` の後 `update(0.5)` を2回（計1秒）で角度が `ROTATE_SPEED_DEG`×1 ±許容誤差、離した後の `update` で変わらない（AC-006-12, AC-006-2）。(5) `is_repeat=True` の回転キーで回転量が増えない（AC-006-21）。(6) 回転の前後で重心の位置が変わらない（端で制限される場合を除く、AC-006-2）。(7) 端の近くで回転して画面からはみ出す場合、端に接する位置へ戻る（D-08, AC-006-8）。(8) ドラッグ中もホイール・回転キーが効く（AC-006-22）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_aim.py`

- [x] T-056 （実装）AimController 3: ホイールとキーによる回転
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-056-aim-rotate
  - 対応: REQ-006 / DES-012
  - 前提: T-055
  - 完了条件: T-055 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/aim.py`

- [x] T-057 （テスト）AimController 4: 制限時間と落下操作
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-057-test-aim-timer
  - 対応: REQ-006（AC-006-4, AC-006-13, AC-006-14, AC-006-15, AC-006-22, AC-006-27）/ DES-012
  - 前提: T-056
  - 完了条件: 次のテストがあり、失敗する。(1) 最初の `update(0)` の後、`remaining_seconds()` が30。`update(0.1)` の後は30（切り上げ）、計29.0秒経過で1（AC-006-13）。(2) 残り5秒より多い間は `time_warning()` が False、5秒以下で True（AC-006-27）。(3) `request_drop()` の後の `update` が True を返す（AC-006-4）。(4) 落下操作なしで計30秒経過した `update` が True を返す（AC-006-14）。(5) 時間切れの後は移動・回転（押し続けている回転キーを含む）で `pose()` が変わらない（AC-006-14）。(6) 落下操作の後は計時が止まり、さらに時間が経っても2回目の True（自動落下）が起きない（AC-006-15）。(7) ドラッグ中の `request_drop()` で落下し、ドラッグが終わる（AC-006-22）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_aim.py`

- [x] T-058 （実装）AimController 4: 制限時間と落下操作
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-058-aim-timer
  - 対応: REQ-006 / DES-012
  - 前提: T-057
  - 完了条件: T-057 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/aim.py`

- [x] T-059 （テスト）表示範囲のスクロール ViewScroller
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-059-test-scroll
  - 対応: REQ-006（AC-006-9, AC-006-24）/ DES-013
  - 前提: T-001
  - 完了条件: 次のテストがあり、失敗する。(1) 余白が150px 以上なら `plan` が現在の `view_top_y` を返す。(2) 余白が150px 未満なら、スクロール後の余白がちょうど150px 以上になる `view_top_y` を返し、その値は現在値より小さい（上方向のみ、AC-006-9）。(3) `start` の後、`update(0.25)` で開始と終了の中間、`update` の合計が0.5秒で終了位置に一致する（AC-006-24）。(4) 途中の値が一方向に単調に変わる（AC-006-24）。(5) 0.5秒経過後に `is_scrolling()` が False
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_scroll.py`

- [x] T-060 （実装）表示範囲のスクロール ViewScroller
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-060-scroll
  - 対応: REQ-006 / DES-013
  - 前提: T-059
  - 完了条件: T-059 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/scroll.py`

- [x] T-061 （テスト）GameState・GameView のデータ型と、GameController 用の偽物
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-061-test-fakes
  - 対応: REQ-001〜REQ-009 / DES-014（3.3 GameView、5章 GameState）、D-04
  - 前提: T-005, T-020, T-031
  - 完了条件: `GameState` が5章の8つの状態を持つこと、`GameView` を3.3のフィールドで作れることのテストがあり、失敗する。テスト用の偽物 `FakeCamera`（`open` の成否と `read` の結果を指定できる）、`FakeExtractor`（返す `ExtractionResult` や例外を指定できる）、`FakeWorld`（`has_floor_contact`・`is_settled` の値を指定でき、`add_piece`・`freeze`・`resume`・`clear` の呼び出しを記録する）がある
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`、`tests/fakes.py`

- [x] T-062 （実装）GameState・GameView のデータ型
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-062-game-types
  - 対応: DES-014
  - 前提: T-061
  - 完了条件: T-061 のデータ型のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-063 （テスト）GameController 1: 対戦の開始とカメラの失敗・再試行
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-063-test-ctrl-start
  - 対応: REQ-001（AC-001-1, AC-001-3）、REQ-002（AC-002-1, AC-002-4, AC-002-5, AC-002-7, AC-002-8）/ DES-014、5章、6章
  - 前提: T-050, T-062
  - 完了条件: 偽物を注入して次のテストがあり、失敗する。(1) `start()` でカメラが開けば CAMERA になり、`view().turn_player` が `rng.choice([1, 2])` の値（AC-001-1, AC-002-5）。(2) CAMERA で `tick` すると `view().preview_frame` にカメラの画像が入る（AC-002-1）。(3) カメラが開けなければ CAMERA_ERROR になり、`message` がある（AC-002-4）。(4) CAMERA 中に `read` が None になったら CAMERA_ERROR。(5) `retry_camera()` で成功すれば CAMERA、失敗すれば CAMERA_ERROR のまま（AC-002-7）。(6) 再試行の前後で `turn_player` が変わらない（1ターン目で確認、AC-002-8。2ターン目での確認は T-069 (6)）。(7) CAMERA・CAMERA_ERROR の `view()` に `turn_player` が入っている（AC-001-3。ほかの状態は T-065 (10)・T-067 (9)・T-069 (7)・T-071 (6) で確認）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-064 （実装）GameController 1: 対戦の開始とカメラの失敗・再試行
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-064-ctrl-start
  - 対応: REQ-001, REQ-002 / DES-014
  - 前提: T-063, T-007
  - 完了条件: T-063 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-065 （テスト）GameController 2: 撮影・確認・撮り直し・候補の作成
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-065-test-ctrl-shoot
  - 対応: REQ-001（AC-001-3）、REQ-002（AC-002-2, AC-002-3）、REQ-003（AC-003-1, AC-003-3）、REQ-004（AC-004-1, AC-004-3, AC-004-4）、REQ-006（AC-006-16）/ DES-014、5章、6章
  - 前提: T-064
  - 完了条件: 次のテストがあり、失敗する。(1) `shoot()` で REVIEW になり、`view().shot_image` が長辺1280に正規化された画像（AC-002-2）。(2) REVIEW で `retake()` すると CAMERA（AC-002-3）。(3) `confirm_shot()` で候補が2つなら SELECT になり、`thumbnails` が2枚（BGRA、背景除去済み）（AC-004-1, AC-003-1）。(4) 候補が1つでも SELECT で、選択するまで AIMING にならない（AC-004-3）。(5) 候補が0個（`method == "none"`）のとき、`message` があり CAMERA に戻り、`turn_player` と `placed_pieces` が変わらない（AC-003-3）。(6) `Extractor` が例外を出したとき、(5) と同じ扱いになる（6章）。(7) SELECT で `retake()` すると候補が破棄され CAMERA、`turn_player` は変わらない（AC-004-4）。(8) 2ターン目の SELECT の候補の確認（AC-002-6）は T-069 (8) に移した。(9) CAMERA・REVIEW・SELECT・CAMERA_ERROR の間、`remaining_seconds` が None（AC-006-16）。(10) REVIEW・SELECT の `view()` に `turn_player` が入っている（AC-001-3）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-066 （実装）GameController 2: 撮影・確認・撮り直し・候補の作成
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-066-ctrl-shoot
  - 対応: REQ-002, REQ-003, REQ-004, REQ-006 / DES-014
  - 前提: T-065, T-027, T-029
  - 完了条件: T-065 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-067 （テスト）GameController 3: 選択・スクロール・落下前の操作
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-067-test-ctrl-aim
  - 対応: REQ-001（AC-001-3）、REQ-004（AC-004-2）、REQ-005（AC-005-1）、REQ-006（AC-006-3, AC-006-9, AC-006-10, AC-006-13, AC-006-23, AC-006-24, AC-006-28）/ DES-014、5章
  - 前提: T-066, T-058, T-060
  - 完了条件: 次のテストがあり、失敗する。(1) `select_candidate(1)` で2番目の候補の形状が `held_piece` になる（AC-004-2, AC-005-1）。(2) 余白が150px 以上なら AIMING になり、`remaining_seconds` が30（AC-006-13）。(3) 余白が150px 未満なら SCROLLING になり、0.5秒の間 `view_top_y` が上方向に連続的に変わり、0.5秒後に AIMING になる（AC-006-9, AC-006-24）。(4) SCROLLING 中の移動・回転・落下の操作で `held_piece` の位置・角度が変わらず、`remaining_seconds` が None（AC-006-28）。(5) AIMING になってから計時が始まる（AC-006-13）。(6) スクロールの前後で `FakeWorld` の位置・速度を変える呼び出しがない（AC-006-10）。(7) AIMING 中は `held_piece` が `add_piece` されていない（AC-006-3）。(8) AIMING 中は `view_top_y` が変わらない（AC-006-23。SIMULATING 中の確認は T-069 (9)）。(9) SCROLLING・AIMING の `view()` に `turn_player` が入っている（AC-001-3）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-068 （実装）GameController 3: 選択・スクロール・落下前の操作
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-068-ctrl-aim
  - 対応: REQ-004, REQ-005, REQ-006 / DES-014
  - 前提: T-067
  - 完了条件: T-067 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-069 （テスト）GameController 4: 落下・静止・ターン交代
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-069-test-ctrl-turn
  - 対応: REQ-001（AC-001-2, AC-001-3）、REQ-002（AC-002-5, AC-002-6, AC-002-8）、REQ-006（AC-006-4, AC-006-14, AC-006-23）、REQ-007（AC-007-6）、REQ-008（AC-008-9）/ DES-014、5章
  - 前提: T-068
  - 完了条件: 次のテストがあり、失敗する。(1) AIMING で `drop()` すると SIMULATING になり、`add_piece` がその時点の位置・角度（ワールド座標に換算済み）で呼ばれる（AC-006-4）。(2) 時間切れでも同じく SIMULATING になる（AC-006-14）。(3) 2ターン目以降の落下では `add_piece` の前に `resume()` が呼ばれる（AC-007-6）。(4) `is_settled()` が True になると `freeze()` が呼ばれ、ターンプレイヤーが交代し、CAMERA になる（AC-001-2, AC-002-5, AC-007-6）。(5) 崩壊しない限り、ターン交代を20回続けても RESULT にならない（AC-008-9）。(6) 2ターン目の CAMERA でカメラの映像が取れなくなり（`read` が None）CAMERA_ERROR になったとき、表示中と `retry_camera()` の前後で `turn_player` と `placed_pieces` が変わらない（AC-002-8。T-063 から移した）。(7) SIMULATING の `view()` に `turn_player` が入っている（AC-001-3）。(8) 2ターン目の SELECT の候補に1ターン目の候補が含まれない（AC-002-6。T-065 から移した）。(9) SIMULATING 中は `view_top_y` が変わらない（AC-006-23。T-067 から移した）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-070 （実装）GameController 4: 落下・静止・ターン交代
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-070-ctrl-turn
  - 対応: REQ-001, REQ-002, REQ-006, REQ-007, REQ-008 / DES-014
  - 前提: T-069
  - 完了条件: T-069 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-071 （テスト）GameController 5: 崩壊と勝敗
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-071-test-ctrl-result
  - 対応: REQ-001（AC-001-3）、REQ-008（AC-008-1, AC-008-3, AC-008-4, AC-008-8, AC-008-10）、REQ-009（AC-009-4）/ DES-014、5章
  - 前提: T-070
  - 完了条件: 次のテストがあり、失敗する。(1) SIMULATING で `has_floor_contact()` が True になると、`is_settled()` が False のままでも RESULT になる（AC-008-1, AC-008-8）。(2) `winner` がターンプレイヤーでない方で、勝者の勝利数だけが1増える（AC-008-3, AC-009-4）。(3) `result_message` が「オブジェクトが床に落ちたため崩壊しました」（AC-008-10）。(4) 崩壊の判定の前後で `view_top_y` が変わらない（AC-008-10）。(5) RESULT で落下前の操作・撮影の操作をしても状態・`placed_pieces` が変わらず、`add_piece` が呼ばれない（AC-008-4）。(6) RESULT の `view()` に `turn_player` が入っている（AC-001-3）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-072 （実装）GameController 5: 崩壊と勝敗
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-072-ctrl-result
  - 対応: REQ-008, REQ-009 / DES-014
  - 前提: T-071
  - 完了条件: T-071 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

- [x] T-073 （テスト）GameController 6: 再対戦
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-073-test-ctrl-rematch
  - 対応: REQ-009（AC-009-1, AC-009-2, AC-009-3, AC-009-5）、REQ-001（AC-001-1）/ DES-014、5章
  - 前提: T-072
  - 完了条件: 次のテストがあり、失敗する。(1) RESULT で `rematch()` すると `placed_pieces` が空になり、ワールドが新しく作られるか `clear()` され、CAMERA になる（AC-009-1）。(2) 前回の候補・サムネイル・撮影画像が `view()` に残らない（AC-009-2）。(3) 先攻が `rng` で新しく決まる（AC-001-1）。(4) 勝利数が0に戻らず、RESULT・対戦中の `view().wins` に入っている（AC-009-3, AC-009-5）。(5) RESULT 以外の状態の `rematch()` は無視される
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`

- [x] T-074 （実装）GameController 6: 再対戦
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-074-ctrl-rematch
  - 対応: REQ-009, REQ-001 / DES-014
  - 前提: T-073
  - 完了条件: T-073 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`

### M5 ui（担当: 伊藤優希）

- [x] T-075 （テスト）座標の換算 LetterboxTransform
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-075-test-letterbox
  - 対応: NFR-004（NFR-004-1, NFR-004-2, NFR-004-3）、REQ-006（AC-006-1）/ DES-015
  - 前提: T-001
  - 完了条件: 次のテストがあり、失敗する。(1) ウィンドウ 1280×720 で `scale == 1`、`offset == (0, 0)`。(2) 2560×1440 で `scale == 2`、`to_game` で 100 ピクセルの移動が 50 になる（NFR-004-3）。(3) 1920×720 で `scale == 1`、左右の黒い帯 `offset == (320, 0)`。1280×1000 で上下の帯 `offset == (0, 140)`（NFR-004-2）。(4) 任意の点で `to_game(to_window(p)) == p`（誤差1e-6）。(5) 幅または高さが0以下で `ValueError`。(6) どのウィンドウの大きさでもゲーム画面の大きさは 1280×720（NFR-004-1）
  - 確認方法: 自動テスト
  - ファイル: `tests/test_ui_coords.py`

- [x] T-076 （実装）座標の換算 LetterboxTransform
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-076-letterbox
  - 対応: NFR-004 / DES-015
  - 前提: T-075
  - 完了条件: T-075 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/ui/coords.py`

- [x] T-077 ウィンドウの骨組み（毎フレームの tick と黒い帯）
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-077-main-window
  - 対応: NFR-004（NFR-004-2）、NFR-002 / DES-016
  - 前提: T-076, T-062
  - 完了条件: `MainWindow` が `QTimer` で約60回/秒 `controller.tick(dt)` を呼び、ウィンドウの大きさの変更・全画面表示でゲーム画面（1280×720 の枠）が縦横同じ倍率で最大の大きさに表示され、余りが黒くなる。偽の `GameController` を使って手動テスト M-15 を行い、結果を PR に書く
  - 確認方法: 手動テスト（M-15）
  - ファイル: `src/ui/main_window.py`

- [x] T-078 撮影・確認・カメラ失敗の画面の描画
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-078-render-camera
  - 対応: REQ-002（AC-002-1, AC-002-2, AC-002-3, AC-002-4, AC-002-7）、REQ-003（AC-003-3）、REQ-001（AC-001-3）、REQ-009（AC-009-3）/ DES-016
  - 前提: T-077
  - 完了条件: CAMERA でカメラの映像、REVIEW で撮影画像と「撮り直し」「確定」ボタン、CAMERA_ERROR でメッセージと「再試行」ボタン、`message` があればその文字列を表示する。どの画面にもターンプレイヤーと両者の勝利数が表示される。ボタンが対応するメソッドを呼ぶ。偽の `GameView` で各画面を表示して確認し、画面の写真を PR に貼る
  - 確認方法: 手動テスト（M-01〜M-03）
  - ファイル: `src/ui/renderer.py`、`src/ui/main_window.py`

- [x] T-079 選択画面の描画とサムネイルのクリック
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-079-render-select
  - 対応: REQ-004（AC-004-1, AC-004-2, AC-004-3, AC-004-4, AC-004-5）、REQ-003（AC-003-1）/ DES-016
  - 前提: T-078
  - 完了条件: `thumbnails` を、拡大・縮小せず（ウィンドウ全体の表示倍率のみ）一覧に並べて表示し、クリックしたサムネイルの番号で `select_candidate` を呼ぶ。「撮り直し」ボタンで `retake` を呼ぶ。大きさの異なる候補2つの偽の `GameView` で、大きさの違いが分かることを確認し、画面の写真を PR に貼る
  - 確認方法: 手動テスト（M-04, M-05）
  - ファイル: `src/ui/renderer.py`、`src/ui/main_window.py`

- [x] T-080 ゲーム画面の描画（土台・床・オブジェクト・残り時間）
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-080-render-game
  - 対応: REQ-005（AC-005-1）、REQ-006（AC-006-7, AC-006-13, AC-006-27）、REQ-008（AC-008-5, AC-008-11）、REQ-001（AC-001-3）、REQ-009（AC-009-3）/ DES-016, D-10
  - 前提: T-078
  - 完了条件: `view_top_y` を使って土台・床（画面の幅全体）・`placed_pieces`・`held_piece` を、切り抜き画像を回転・配置して描く（D-10）。残り時間を整数で表示し、`time_warning` が True なら赤、False なら通常の色にする。ターンプレイヤーと両者の勝利数を表示する。偽の `GameView` で確認し、画面の写真を PR に貼る
  - 確認方法: 手動テスト（M-06, M-11）
  - ファイル: `src/ui/renderer.py`

- [x] T-081 落下前の入力の中継（マウス・キー・ホイール）
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-081-input-relay
  - 対応: REQ-006（AC-006-1, AC-006-5, AC-006-6, AC-006-11, AC-006-12, AC-006-17, AC-006-18, AC-006-19, AC-006-20, AC-006-21, AC-006-22, AC-006-26）、NFR-004（NFR-004-3）/ DES-016
  - 前提: T-076, T-077
  - 完了条件: 左ボタンの押下・移動・解放を `to_game` で換算して `drag_*` に、←/A・→/D を `key_move`、Z/Q・X/E の押下・解放を `rotate_key`、Space を `drop` に、`isAutoRepeat()` を `is_repeat` に、ホイールの `angleDelta().y()` を `wheel` に渡す。マウスのクリックを `drop` に渡さない。手動テスト M-07〜M-10 を Windows・macOS で行い、結果を PR に書く
  - 確認方法: 手動テスト（M-07〜M-10）
  - ファイル: `src/ui/main_window.py`

- [x] T-082 勝敗画面の描画と再対戦ボタン
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-082-render-result
  - 対応: REQ-008（AC-008-3, AC-008-4, AC-008-10）、REQ-009（AC-009-1, AC-009-3）/ DES-016
  - 前提: T-080
  - 完了条件: RESULT で勝者・敗者、`result_message`、両者の勝利数、「再対戦」ボタンを表示し、ボタンで `rematch` を呼ぶ。表示範囲はそのまま（`view_top_y` を使う）。偽の `GameView` で確認し、画面の写真を PR に貼る
  - 確認方法: 手動テスト（M-12, M-13）
  - ファイル: `src/ui/renderer.py`、`src/ui/main_window.py`

- [x] T-083 アプリの組み立て main() とモデル読み込み失敗の表示
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-083-main
  - 対応: REQ-003（モデルの読み込み）、NFR-001 / DES-017、6章、D-09
  - 前提: T-016, T-018, T-041, T-074, T-082
  - 完了条件: `python -m src.main`（または `python src/main.py`）で、モデルを読み込んでからウィンドウが開き、最初の対戦が始まる。`MODEL_PATH` を存在しないパスにしたとき、モデルファイルの場所を含むエラーメッセージを表示して終了する（D-09 の人間の確認が済んでいること）
  - 確認方法: 手動テスト（M-14）
  - ファイル: `src/main.py`

## 統合と確認
- [ ] T-084 全モジュールの結合
  - 担当者:
  - 担当モジュール: 全員（M5 ui の担当者が進行する）
  - ブランチ: T-084-integration
  - 対応: REQ-001〜REQ-009 / DES-001〜DES-017
  - 前提: T-083
  - 完了条件: 本物の `Camera`・`Extractor`・`PhysicsWorld` を使い、2人で撮影→選択→落下→ターン交代→崩壊→勝敗→再対戦までを1回通して遊べる。見つかった不具合はタスクを追加して直す（このタスクでは直さない）
  - 確認方法: 手動テスト
  - ファイル: なし（不具合があれば tasks.md に追記）

- [ ] T-085 全テストの実行
  - 担当者:
  - 担当モジュール: 全員（各自の PC で実行する）
  - ブランチ: T-085-all-tests
  - 対応: 全 REQ / NFR
  - 前提: T-084
  - 完了条件: `python -m unittest discover -s tests -v` が Windows と macOS の両方ですべて通る。結果を PR に貼る
  - 確認方法: 自動テスト
  - ファイル: なし

- [ ] T-086 手動テスト
  - 担当者:
  - 担当モジュール: 全員
  - ブランチ: T-086-manual-test
  - 対応: 下の「手動テスト項目」の AC
  - 前提: T-084
  - 完了条件: 手動テスト項目 M-01〜M-17 を Windows と macOS で行い、表の Windows・macOS 欄に ○× を記入する
  - 確認方法: 手動テスト
  - ファイル: `docs/specs/tasks.md`（表の記入）

- [ ] T-087 切り抜き精度の目視判定
  - 担当者:（3人全員）
  - 担当モジュール: 全員（AC-003-4 により3人で判定する）
  - ブランチ: T-087-visual-review
  - 対応: REQ-003（AC-003-2, AC-003-4, AC-003-7, AC-003-8）
  - 前提: T-003, T-016
  - 完了条件: `data/test_images/extraction/` の20枚の抽出結果を3人がそれぞれ判定項目(a)〜(c)で判定し、`docs/reviews/acceptance_review.md` に画像ごと・判定者ごと・項目ごとの○×表と合格枚数の合計を記録する。合格（2人以上が(a)〜(c)すべて○）が16枚以上である
  - 確認方法: 手動テスト
  - ファイル: `docs/reviews/acceptance_review.md`

- [ ] T-088 物体抽出の処理時間の計測
  - 担当者:
  - 担当モジュール: M1 vision（抽出の処理時間のため）
  - ブランチ: T-088-nfr001
  - 対応: NFR-001（NFR-001-1, NFR-001-2, NFR-001-3）
  - 前提: T-084, T-003
  - 完了条件: チームで最も性能の低いノートPC（GPU なし）で、20枚それぞれについて確定操作から選択画面（または AC-003-3 のメッセージ）までの時間を、対戦の最初のターンを含めて計測し、すべて5秒以内である。PC の機種・CPU・メモリ・OS と画像ごとの結果を `docs/reviews/acceptance_review.md` に記録する
  - 確認方法: 手動テスト
  - ファイル: `docs/reviews/acceptance_review.md`

- [ ] T-089 フレームレートと判定確定までの時間の計測
  - 担当者:
  - 担当モジュール: M3 physics（物理演算の性能のため）
  - ブランチ: T-089-nfr002-003
  - 対応: NFR-002（NFR-002-1, NFR-002-2, NFR-002-3）、NFR-003（NFR-003-1, NFR-003-2）
  - 前提: T-084, T-044
  - 完了条件: T-088 と同じ PC で、(1) 頂点数300のオブジェクト30個を積んだ状態（`tests/data/layouts/` の (3)）で落下させ、落下から判定確定（または崩壊判定）までの平均フレームレートが30fps以上。(2) 5種類の配置それぞれで、崩壊しなければ落下から10秒以内に判定が確定する。計測条件と結果を `docs/reviews/acceptance_review.md` に記録する（30個を超える状態は計測しない）
  - 確認方法: 手動テスト
  - ファイル: `docs/reviews/acceptance_review.md`

- [ ] T-090 先攻の決定方法のコードレビュー
  - 担当者:（T-050 の作成者以外）
  - 担当モジュール: M4 game 以外の担当者（T-050 の作成者以外がレビューする）
  - ブランチ: T-090-review-first-player
  - 対応: REQ-001（AC-001-4）
  - 前提: T-074
  - 完了条件: `src/game/turn.py` と `src/game/controller.py` を読み、先攻が標準ライブラリの乱数で [1, 2] から等確率に1つを選ぶ方法で決まっていること、前回の先攻・勝敗を使っていないことを確認し、結果を `docs/reviews/acceptance_review.md` に記録する
  - 確認方法: 手動テスト（コードレビュー）
  - ファイル: `docs/reviews/acceptance_review.md`

## CR-001: ゲーム画面の演出とターンプレイヤーの表示
- [ ] T-091 （テスト）GameView の placed_players
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-091-test-placed-players
  - 対応: REQ-001（AC-001-6）/ DES-014、3.3
  - 前提: T-074
  - 完了条件: 次のテストがあり、失敗する。(1) 落下するたびに `view().placed_players` が `placed_pieces` と同じ長さになり、最後の要素がそのターンのターンプレイヤーになる（先攻 1・2 の両方、3ターン以上）。(2) 崩壊して RESULT になっても、崩したプレイヤーが最後の要素に入っている。(3) 再対戦で空になる。(4) 落下前（AIMING）には落下前のオブジェクトの分が入らない
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_controller.py`
- [ ] T-092 （実装）GameView の placed_players
  - 担当者: 伊藤優希
  - 担当モジュール: M4 game
  - ブランチ: T-092-placed-players
  - 対応: REQ-001（AC-001-6）/ DES-014、3.3
  - 前提: T-091
  - 完了条件: T-091 のテストが通る。既存のテストも通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/controller.py`
- [ ] T-093 （テスト）演出の判定 EffectTracker
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-093-test-effects
  - 対応: REQ-001（AC-001-5）、REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）/ DES-018
  - 前提: なし
  - 完了条件: 次のテストがあり、失敗する（`GameView` と時刻は固定の値を渡す）。(1) 最初の `view` で `first_player`（先攻のプレイヤー）が1.5秒起き、その間 `blocks_input` が True、後は False。(2) RESULT → CAMERA（再対戦）でも同じ。(3) SIMULATING → CAMERA で `safe`（落としたプレイヤー）が1.0秒、続けて `turn`（新しいターンプレイヤー）が1.5秒起き、その間 `blocks_input` が True。SIMULATING → CAMERA_ERROR でも同じ。(4) SIMULATING → RESULT で `collapse` が1.0秒起き、その間 `blocks_input` が True。その後 RESULT の間 `confetti`（勝者）が続き、`blocks_input` は False。(5) CAMERA → REVIEW などほかの変化では演出が起きない。(6) `progress` が演出の始めで 0.0、終わりで 1.0 に近づく
  - 確認方法: 自動テスト
  - ファイル: `tests/test_ui_effects.py`
- [ ] T-094 （実装）演出の判定 EffectTracker
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-094-effects
  - 対応: REQ-001（AC-001-5）、REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）/ DES-018
  - 前提: T-093
  - 完了条件: T-093 のテストが通る
  - 確認方法: 自動テスト
  - ファイル: `src/ui/effects.py`
- [ ] T-095 （実装）プレイヤーの色・ターンプレイヤーの表示・外周の枠・オブジェクトの縁・残り時間の拡大縮小
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-095-player-colors
  - 対応: REQ-001（AC-001-3, AC-001-6, AC-001-7）、REQ-006（AC-006-27, AC-006-29）/ DES-016、requirements.md 4章 ①〜④・⑥
  - 前提: T-092
  - 完了条件: ヘッダーのターンプレイヤーの表示がプレイヤーの色の帯の上に文字の高さ 40px 以上で出る。対戦中、外周がターンプレイヤーの色の枠で囲まれる。落下前・積まれたオブジェクトの縁がプレイヤーの色で描かれる。残り5秒以下で数字が赤くなり、1秒ごとに拡大・縮小する。`test_ui_*.py` と既存のテストが通る
  - 確認方法: 手動テスト（M-18, M-19, M-20）
  - ファイル: `src/ui/renderer.py`
- [ ] T-096 （実装）演出の描画とクリックの停止
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-096-effects-draw
  - 対応: REQ-001（AC-001-5）、REQ-008（AC-008-12, AC-008-13）、REQ-009（AC-009-7）/ DES-016, DES-018、requirements.md 4章 ⑤・⑦
  - 前提: T-094, T-095
  - 完了条件: `MainWindow` が毎フレーム `EffectTracker.update` を呼び、`Renderer` が `first_player`・`turn`・`safe` の大きな文字、`collapse` の画面の揺れと「崩壊！」、`confetti` の紙吹雪を描く。`collapse` の間は勝敗のパネルを描かない。`blocks_input` が True の間、ボタン・サムネイルのクリックを controller に渡さない。フレームレートが 30fps を下回らない（NFR-002）
  - 確認方法: 手動テスト（M-21, M-22, M-23）
  - ファイル: `src/ui/main_window.py`, `src/ui/renderer.py`

## 追加タスク（変更要求なし）
- [ ] T-109 撮影・確認・選択の画面に「今の盤面」を表示する
  - 担当者: 伊藤優希
  - 担当モジュール: M5 ui
  - ブランチ: T-109-board-preview
  - 対応: REQ-002, REQ-004（画面表示）/ DES-016。**requirements.md・design.md には未記載**（伊藤の指示により変更要求を出さずに追加したタスク。2026-12-08）
  - 前提: T-096
  - 完了条件: CAMERA・REVIEW・SELECT の画面で、カメラの映像・撮影画像・サムネイルを左に寄せ、右側の枠に積まれたオブジェクト・土台・床を縮小して表示する。表示する範囲は、土台と積まれたオブジェクトを囲む範囲に余白を足したもの（縦はタワーのいちばん高い点の少し上から床まで。タワーが高い・横に広がるほど縮小する）。オブジェクトの縁は落としたプレイヤーの色（AC-001-6 と同じ）。盤面の枠は映像・サムネイル・ボタンと重ならない。`tests/test_ui_board.py` と既存のテストが通る
  - 確認方法: 自動テスト（範囲・倍率・配置）、手動テスト（M-27）
  - ファイル: `src/ui/renderer.py`, `tests/test_ui_board.py`
| No | AC | 手順 | 期待結果 | Windows | macOS |
|----|----|------|----------|---------|-------|
| M-01 | AC-002-1, AC-002-5, AC-001-1, AC-001-3 | アプリを起動する | 内蔵カメラの映像がリアルタイムに表示され、先攻のプレイヤーと「〜のターン」が表示される | | |
| M-02 | AC-002-2, AC-002-3, AC-003-1 | 撮影ボタンを押し、確認画面で「撮り直し」を押す。もう一度撮影して「確定」を押す | 撮影した画像が表示され、撮り直しで撮影画面に戻る。確定で背景を除去した切り抜き結果が表示される | | |
| M-03 | AC-002-4, AC-002-7, AC-002-8 | カメラを他のアプリで使用中にする（または macOS でカメラの許可を外す）。起動または2ターン目でメッセージを確認し、カメラを使える状態にして「再試行」を押す | メッセージと「再試行」ボタンが表示される。再試行で撮影画面に戻り、ターンプレイヤーと積まれたオブジェクトは変わっていない。使えないままの再試行ではメッセージに戻る | | |
| M-04 | AC-004-1, AC-004-2, AC-004-5 | 大きさの異なる物体を2つ並べて撮影し確定する。一方のサムネイルをクリックする | 2つのサムネイルが大きさの違いが分かる縮尺で並び、クリックした物体がゲーム画面に出る | | |
| M-05 | AC-004-3, AC-004-4, AC-003-3 | 物体1つを撮影して確定し、選択画面で「撮り直し」を押す。次に何も置かずに撮影して確定する | 1つでも選択画面になり、クリックするまで確定しない。撮り直しで同じプレイヤーの撮影画面に戻る。何もない画像ではメッセージが出て撮影画面に戻る | | |
| M-06 | AC-005-1, AC-005-3, AC-006-7 | 同じ物体（例: 本）を正面と横から撮影し、それぞれのターンで使う | 輪郭に沿った形のオブジェクトが画面上端から一定の高さに出て、撮影の向きで形が変わる | | |
| M-07 | AC-006-1, AC-006-17, AC-006-8, NFR-004-3 | オブジェクトをドラッグして左右・上下に動かす。外側から始めたドラッグ、ボタンを押さないカーソル移動も試す。ウィンドウを2倍の大きさにして同じ操作をする | 左右にだけカーソルに合わせて動き、画面の端で止まる。外側からのドラッグとカーソル移動では動かない。ウィンドウの大きさを変えてもカーソルとオブジェクトがずれない | | |
| M-08 | AC-006-5, AC-006-6, AC-006-18, AC-006-20, AC-006-22 | ←・→・A・D を1回ずつ押す。→ を押し続ける。ドラッグ中に → を押す | 1回ごとに一定量動き、矢印キーと A/D は同じ動き。押し続けると OS のキーリピートの間隔で動き続ける。ドラッグ中の移動キーは無視される | | |
| M-09 | AC-006-2, AC-006-11, AC-006-12, AC-006-21, AC-006-26 | Z・Q・X・E を押し続けて離す。マウスホイールを1目盛り上へ回す。トラックパッドで少しスクロールする | 押している間なめらかに回転し、離すと止まる（Z/Q 左回り、X/E 右回り）。ホイールの上スクロールで右回り、トラックパッドでは回した量に応じて少しずつ回る | | |
| M-10 | AC-006-4, AC-006-19, AC-006-22, AC-006-3 | 落下前に左クリックする。ドラッグ中に Space を押す | クリックでは落ちない。落下前は重力で動かない。Space でその位置・角度から落下する | | |
| M-11 | AC-006-13, AC-006-27, AC-006-14, AC-006-15 | 落下前に何もせず待つ。別のターンで残り10秒の時点で Space を押す | 残り時間が30から整数で減り、5以下で赤くなり、0で自動的に落下する。Space で落とすと計時が止まる | | |
| M-12 | AC-008-1, AC-008-3, AC-008-10, AC-008-4, AC-009-4 | 土台の外へ物体を落とす | 床に触れたら勝敗が表示され、落としたプレイヤーが敗者になり、「オブジェクトが床に落ちたため崩壊しました」が表示される。以降の落下前の操作は受け付けない。勝者の勝利数が1増える | | |
| M-13 | AC-009-1, AC-009-2, AC-009-3, AC-009-5 | 勝敗表示で「再対戦」を押す | 積まれたオブジェクトが消え、先攻が表示され、撮影画面から始まる。勝利数は保持されている | | |
| M-14 | REQ-003（備考）, D-09 | `models/yolov8n-seg.onnx` の名前を一時的に変えて起動する | モデルファイルの場所を含むエラーメッセージが表示され、アプリが終了する | | |
| M-15 | NFR-004-1, NFR-004-2 | ウィンドウを横長・縦長に変え、全画面表示にする | ゲーム画面が縦横同じ倍率で最大の大きさに表示され、余りが黒くなる | | |
| M-16 | AC-006-9, AC-006-23, AC-006-24, AC-006-28, AC-006-10 | タワーを高く積み、落下開始の高さに近づける | ターンの開始時だけ0.5秒かけて上へなめらかにスクロールし、その間は操作できず残り時間も減らない。スクロールでタワーの位置は変わらない。落下中は画面が動かない | | |
| M-17 | AC-007-1, AC-007-2, AC-007-3, AC-005-9 | L字形・U字形の物体を積み、別の物体をぶつける | オブジェクトが重ならずに積み重なり、凹みにはまる。押された物体も動く | | |
| M-18 | AC-001-3, AC-001-7 | 対戦中の各画面（撮影・確認・選択・落下前・落下中）を見る。ターンを交代させる | ヘッダーのターンプレイヤーの表示が、その色（1 = 赤、2 = 青）の帯の上に大きく出る。外周がターンプレイヤーの色の枠で囲まれ、交代すると色が変わる | | |
| M-19 | AC-001-6 | 両プレイヤーで3つ以上積む | 落下前・落下中・積まれたオブジェクトの縁が、落としたプレイヤーの色で描かれる | | |
| M-20 | AC-006-27, AC-006-29 | 落下前に何もせず待つ | 残り5秒以下で数字が赤くなり、1秒ごとに拡大・縮小する | | |
| M-21 | AC-001-5, AC-008-12 | アプリを起動する。崩壊させずに落として静止させる。演出の間に「撮影」を押す | 起動時に「先攻はプレイヤーN！」が出る。静止すると「セーフ！」→「プレイヤーNのターン！」が出る。演出の間は「撮影」を押しても撮影されない | | |
| M-22 | AC-008-13, AC-009-7, AC-008-10 | 土台の外へ落として崩壊させる。「崩壊！」の間に再対戦の位置を押す | 画面が揺れて「崩壊！」が出てから勝敗が表示され、勝者の色の紙吹雪が降る。表示範囲はスクロールしない。「崩壊！」の間は再対戦しない | | |
| M-23 | AC-001-5, NFR-002 | 勝敗表示から「再対戦」を押す。演出の間のフレームレートを見る | 「先攻はプレイヤーN！」が出る。演出の間も動きが滑らか（30fps 以上） | | |
| M-27 | T-109 | 3つ以上積んでから、撮影・確認・選択の画面を見る。タワーを高くしてもう一度見る | 右側の枠に今の盤面（土台・床・積まれたオブジェクト）が、落としたプレイヤーの色の縁つきで出る。タワーが高くなると、全体が収まるよう小さくなる | | |

## 変更履歴
| バージョン | 日付 | 変更内容 |
|------------|------|----------|
| v0.1 | | 初版 |
| v1.9 | 2026-12-16 | 題名のアプリ名を「Pictower」にした（requirements.md v1.11、TBD-22） |
| v1.8 | 2026-12-08 | T-018 を完了 [x] にした（Windows でのカメラの起動を確認したため。口頭の報告） |
| v1.7 | 2026-12-08 | 「追加タスク（変更要求なし）」に T-109（撮影・確認・選択の画面に今の盤面を表示する）を、手動テスト項目に M-27 を追加。伊藤の指示により変更要求を出さずに追加したため、requirements.md・design.md には未記載 |
| v1.6 | 2026-12-08 | CR-001 を反映（requirements.md v1.1、design.md v0.6 に対応）。「CR-001: ゲーム画面の演出とターンプレイヤーの表示」に T-091〜T-096 を追加し、手動テスト項目 M-18〜M-23 を追加 |
| v1.5 | 2026-12-07 | マージ済みの M4・M5 の T-056〜T-058・T-063〜T-074・T-077〜T-083 を完了 [x] にした |
| v1.4 | 2026-12-07 | T-042 の完了条件の「3.3の JSON 形式」を「DES-010 の JSON 形式」に直した。マージ済みの M3 の T-030〜T-046 を完了 [x] にした（T-046 は T-045 のテストが今の実装で通ったため調整不要）。対応する design.md のバージョンを v0.5 に更新 |
| v1.3 | 2026-12-07 | T-067 の完了条件 (8) のうち SIMULATING 中の `view_top_y`（AC-006-23）の確認を T-069 (9) に移した。落下して SIMULATING になる処理は T-070 で実装するため、T-068 の時点では確かめられないため（v1.1・v1.2 と同じ理由）。T-069・T-071・T-073 には同じ問題がないことを確認した |
| v1.2 | 2026-12-07 | T-065 の完了条件 (8)（2ターン目の候補に1ターン目の候補が含まれない、AC-002-6）を T-069 (8) に移した。2ターン目に進むターン交代は T-070 で実装するため、T-066 の時点では確かめられないため（v1.1 の T-063 と同じ理由） |
| v1.1 | 2026-12-07 | T-063 の完了条件 (6)・(7) を、T-064 の時点で確かめられる範囲（1ターン目、CAMERA・CAMERA_ERROR）に絞った。2ターン目での AC-002-8 の確認を T-069 (6) に移し、ほかの状態の `turn_player`（AC-001-3）の確認を T-065 (10)・T-067 (9)・T-069 (7)・T-071 (6) に追加した。2ターン目に進む流れ・ほかの状態は T-066〜T-072 で実装するため、元の条件では T-064 が T-072 まで完了できなかった |
| v1.0 | 2026-12-07 | M4・M5 の担当に伊藤優希を記入し、T-052〜T-058・T-062〜T-074・T-077〜T-083 の担当者に伊藤優希を記入した。マージ済みの T-052〜T-055・T-062 を完了 [x] にした |
| v0.9 | 2026-12-06 | T-002〜T-029 の担当者と M1・M2 の担当に中嶋亮介を記入し、マージ済みの T-002〜T-017・T-019〜T-029 を完了 [x] にした（T-018 は Windows での手動確認が済んでいないため未完了のまま） |
| v0.8 | 2026-12-06 | T-026 (5) の「重心」を多角形の面としての重心と明記した（design.md v0.3 の D-12）。対応する design.md のバージョンを v0.3 に更新 |
| v0.7 | 2026-12-06 | T-048・T-051・T-061 の担当者に伊藤優希を記入し、マージ済みのため完了 [x] にした |
| v0.6 | 2026-12-06 | T-050・T-060・T-076 の担当者に伊藤優希を記入し、マージ済みのため完了 [x] にした |
| v0.5 | 2026-12-02 | T-075 の担当者に伊藤優希を記入。マージ済みの T-049・T-059・T-075 を完了 [x] にした |
| v0.4 | 2026-12-02 | T-001・T-047・T-049・T-059 の担当者に伊藤優希を記入。マージ済みの T-001・T-047 を完了 [x] にした |
| v0.3 | 2026-12-01 | 各タスクに「担当モジュール」（M1〜M5、共通・全員）を追加 |
| v0.2 | 2026-12-01 | requirements.md v1.0 と design.md v0.1 から T-001〜T-090 と手動テスト項目 M-01〜M-17 を作成。依存関係の順（共通 → M1 → M2 → M3 → M4 → M5 → 統合）に並べ、テストのタスクを実装のタスクの前に置いた |
