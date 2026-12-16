# 追加タスクリスト（M1 vision・M2 shape）: Pictower

- バージョン: v0.6
- 対応: requirements.md v1.4 / design.md v0.8 / change_requests.md の CR-002・CR-003

## このファイルについて
- docs/specs/tasks.md に載っていない、M1 vision・M2 shape に関わる追加のタスクをまとめる（tasks.md への同時の書き込みでの衝突を避けるため、別のファイルにした）。
- 記入ルール・並べ方・ブランチ名は tasks.md と同じ（1タスクは30分以内、テストのタスクを先に、1タスク = 1ブランチ = 1PR、完了したら [x]）。
- タスク ID は tasks.md の続き（T-097〜）、手動テスト項目の番号も tasks.md の続き（M-24〜）とする。
- **各 CR が承認されるまで、そのタスクを始めない**。承認の後、requirements.md・design.md に反映してから実装する。

## CR-002: オブジェクトの大きさの値（TBD-27）

- [x] T-097 （テスト）config の大きさの値
  - 担当者: 伊藤優希（config は M4 のため。了承を得て中嶋亮介が行ってもよい）
  - 担当モジュール: M4 game（値を使うのは M2 shape）
  - ブランチ: T-097-test-size-params
  - 対応: REQ-005（AC-005-4, AC-005-6, AC-005-7）/ 3.4、TBD-27
  - 前提: CR-002 の承認と requirements.md・design.md への反映
  - 完了条件: `tests/test_game_config.py` に、`SIZE_PARAMS` が `base_scale=0.15`、`area_min=2500`、`area_max=20000`、`length_min=50`、`length_max=180` であることのテストを加え、失敗することを確認する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_config.py`

- [x] T-098 （実装）config の大きさの値
  - 担当者: 伊藤優希（了承を得て中嶋亮介が行ってもよい）
  - 担当モジュール: M4 game
  - ブランチ: T-098-size-params
  - 対応: REQ-005（AC-005-4, AC-005-6, AC-005-7）/ 3.4、TBD-27
  - 前提: T-097
  - 完了条件: `src/game/config.py` の `SIZE_PARAMS` を CR-002 の値にし、コメントの「仮」を「暫定値（TBD-27、CR-002）」に直す。T-097 のテストと既存のテストがすべて通る
  - 確認方法: 自動テスト
  - ファイル: `src/game/config.py`

- [ ] T-099 （確認）試遊での大きさ
  - 担当者: 中嶋亮介
  - 担当モジュール: M2 shape
  - ブランチ: なし（結果は CR-002 の「反映結果」の下にメモとして残す）
  - 対応: REQ-005, REQ-004（AC-004-5）
  - 前提: T-098
  - 完了条件: 手動テスト M-24 を行う。大きさが極端な場合は値の見直しを CR-002 に追記してチームに諮る
  - 確認方法: 手動テスト（M-24）
  - ファイル: なし

## CR-003: 検出されない物体を減らす

- [x] T-100 追加のテスト画像（実際の撮影で検出されなかった物体）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-100-extra-images
  - 対応: REQ-003（AC-003-1）
  - 前提: なし（CR-003 の判断の材料にするため、承認の前に行ってよい）
  - 完了条件: メガネケース・絵本など、試遊で検出されなかった物体を、実際に遊ぶときと同じ机の上で撮影した画像を `data/test_images/extraction_extra/` に置く（AC-003-2 の20枚の構成は変えない）。今の `Extractor` での結果（method・候補の数）を PR に書く
  - 確認方法: 目視
  - ファイル: `data/test_images/extraction_extra/*.jpg`

- [ ] ~~T-101 （テスト）YOLO と従来手法の併用~~ **取り下げ**（2026-12-08。CR-003 で A 案を採用しないことにしたため）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-101-test-merge-candidates
  - 対応: REQ-003（AC-003-5, AC-003-6 の CR-003 による変更後）/ DES-003
  - 前提: CR-003 の A の承認と requirements.md・design.md への反映
  - 完了条件: `tests/test_vision.py` に次のテストを書き、失敗することを確認する。(1) YOLO の候補があっても、重ならない従来手法の候補が加わり `method="both"` になる (2) YOLO の候補とマスクの IoU が〈重なりの閾値〉以上の従来手法の候補は加わらない (3) 順序が YOLO（信頼度の高い順）→ 従来手法（面積の大きい順）になる (4) 〈候補の最大数〉を設けた場合、それを超えない。既存の「YOLO で検出したら従来手法を加えない」テストは新しい規則に合わせて書き換える。YOLO と従来手法は偽物に差し替えて、結果を決められるようにする
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [ ] ~~T-102 （実装）YOLO と従来手法の併用~~ **取り下げ**（同上）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-102-merge-candidates
  - 対応: REQ-003（AC-003-5, AC-003-6）/ DES-003
  - 前提: T-101
  - 完了条件: `Extractor.extract_candidates` を DES-003 の新しい手順にし、T-101 のテストと既存のテストがすべて通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [ ] ~~T-103 （確認）併用の後の受け入れと処理時間~~ **取り下げ**（同上。受け入れと処理時間の確認は T-118 で行う）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-103-recheck-extraction
  - 対応: REQ-003（AC-003-2, AC-003-8）、NFR-001-1
  - 前提: T-100, T-102
  - 完了条件: テスト画像20枚で AC-003-2 の目視判定をやり直し（16枚以上で合格）、`extraction_extra/` の画像で目的の物体が候補に出ることを確かめる（M-25）。処理時間が5秒以内であることを T-088 と同じ方法で確かめる。結果を docs/reviews/acceptance_review.md に記録する
  - 確認方法: 目視、計測、手動テスト（M-25）
  - ファイル: `docs/reviews/acceptance_review.md`

- [x] T-104 （検証）物体の種類によらない領域分割モデル（FastSAM-s など）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-104-spike-fastsam（検証用。main にはマージしない）
  - 対応: REQ-003、NFR-001-1 / CR-003 の B
  - 前提: CR-003 の B の検証を行うとチームで決め、ultralytics を FastSAM の ONNX 変換にも使うことについて人間の確認を得ていること（AGENTS.md、TBD-40）
  - 完了条件: 変換した ONNX を `cv2.dnn` で読み込めるか、テスト画像20枚と `extraction_extra/` での切り抜きの質、1枚あたりの処理時間を CR-003 に追記する。採用するかはその結果をもとに別の CR で決める
  - 確認方法: 目視、計測
  - ファイル: `docs/specs/change_requests.md`（結果の追記のみ）

## CR-003: FastSAM-s を主軸にした物体抽出（B' 案）
- タスク ID は T-111〜、手動テスト項目の番号は M-28〜とする（T-109・M-27 は tasks.md、T-110 は tasks_m3.md で使われているため）。
- CR-003 は 2026-12-08 に承認され、requirements.md v1.4・design.md v0.8 に反映した。T-112 以降を進めてよい。

- [x] T-111 （確認）実際のカメラの画像での B' 案の確認（2026-12-08、口頭の報告。画像の保存と数値の比較は行っていない。結果は CR-003 の「実際のカメラでの確認」）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-111-camera-images（画像と結果の記録。評価のスクリプトは T-104-spike-fastsam のものを使う）
  - 対応: REQ-003（AC-003-1、変更案の AC-003-10）、NFR-001 / CR-003
  - 前提: T-104
  - 完了条件: 実際のカメラ（アプリの撮影画面）で、机の上・手が写る・複数の物体を並べる条件の画像を撮り、`data/test_images/extraction_camera/` に置く（枚数は TBD-46 の案として10枚以上。T-104 の値の調整には使っていない画像にする）。今の方式と B' 案を `spikes/fastsam/evaluate.py` で比べ、検出数・不要な候補の数・処理時間を CR-003 に追記する。AI 生成画像（extraction_extra）と結果が大きく違う場合は、後処理の値の見直しを CR-003 に追記してチームに諮る
  - 確認方法: 目視、計測（M-28）
  - ファイル: `data/test_images/extraction_camera/*`、`docs/specs/change_requests.md`（結果の追記のみ）

- [x] T-112 （テスト）FastSamParams と ExtractionResult・Candidate の値の追加（PR #121）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-112-test-fastsam-params
  - 対応: REQ-003（AC-003-9）/ 3.3
  - 前提: CR-003 の正式採用と仕様への反映
  - 完了条件: `tests/test_vision.py` に、`FastSamParams` を項目の順で作れること・既定値がないこと（`SizeParams` と同じ）、`Candidate.source` と `ExtractionResult.method` に `"fastsam"` を使えることのテストを書き、失敗することを確認する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-113 （実装）FastSamParams と ExtractionResult・Candidate の値の追加（PR #122）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-113-fastsam-params
  - 対応: REQ-003（AC-003-9）/ 3.3
  - 前提: T-112
  - 完了条件: `src/vision/extraction.py` に `FastSamParams` を加え、型の注記に `"fastsam"` を加える。T-112 のテストと既存のテストがすべて通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-114 （テスト）FastSAM-s による抽出と後処理（PR #123）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-114-test-fastsam-extract
  - 対応: REQ-003（変更案の AC-003-5, AC-003-6, AC-003-9）/ DES-003
  - 前提: T-113
  - 完了条件: 次のテストを書き、失敗することを確認する。(1) `fastsam_model_path=None` なら今と同じ動き（既存のテストはそのまま） (2) 合成したマスクで、後処理の各規則（面積・手・包含関係・破片の統合・画面の端・上限）が設計どおりに働く (3) FastSAM の候補が0個のとき今の方式に戻る (4) FastSAM のモデルファイルを読めないと `ModelLoadError` (5) `data/test_images/extraction/` と `extraction_extra/` の画像で、例外なく候補の一覧が返る。FastSAM と YOLO の推論結果は偽物に差し替えて決められるようにする
  - 確認方法: 自動テスト
  - ファイル: `tests/test_vision.py`

- [x] T-115 （実装）FastSAM-s による抽出と後処理（PR #125）
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-115-fastsam-extract
  - 対応: REQ-003（AC-003-5, AC-003-6, AC-003-9）/ DES-003
  - 前提: T-114
  - 完了条件: `Extractor` に FastSAM-s の読み込み・推論・後処理と、今の方式への戻しを加える（`spikes/fastsam/pipeline.py` の試作を、仕様と設計に合わせて書き直す）。今の YOLO と従来手法の実装は削除しない。T-114 のテストと既存のテストがすべて通る
  - 確認方法: 自動テスト
  - ファイル: `src/vision/extraction.py`

- [x] T-116 （テスト）config の FastSAM の定数（PR #126。伊藤優希の了承を得て中嶋亮介が行った）
  - 担当者: 伊藤優希（config は M4 のため。了承を得て中嶋亮介が行ってもよい）
  - 担当モジュール: M4 game
  - ブランチ: T-116-test-fastsam-config
  - 対応: REQ-003（備考、AC-003-9）/ 3.4
  - 前提: T-113
  - 完了条件: `tests/test_game_config.py` に、`FASTSAM_MODEL_PATH` が `models/FastSAM-s.onnx` を指すこと、`FASTSAM_PARAMS` が TBD-45 の値であることのテストを書き、失敗することを確認する
  - 確認方法: 自動テスト
  - ファイル: `tests/test_game_config.py`

- [x] T-117 （実装）config の FastSAM の定数と main の組み立て（PR #127。伊藤優希の了承を得て中嶋亮介が行った。手動テスト M-28（アプリを起動して撮影から選択画面まで進める）の結果は未記録）
  - 担当者: 伊藤優希（了承を得て中嶋亮介が行ってもよい）
  - 担当モジュール: M4 game、M5 ui（`main.py` の1行）
  - ブランチ: T-117-fastsam-config
  - 対応: REQ-003（備考、AC-003-9）/ 3.4、DES-017
  - 前提: T-115, T-116
  - 完了条件: `src/game/config.py` に `FASTSAM_MODEL_PATH`・`FASTSAM_PARAMS` を加え、`src/main.py` の `Extractor(...)` にこの2つを渡す。`models/FastSAM-s.onnx` を置く（変換は開発時のみ、リポジトリの外の仮想環境で `spikes/fastsam/export_fastsam.py` と同じ手順で行う）。テストがすべて通り、アプリを起動して撮影から選択画面まで進める
  - 確認方法: 自動テスト、手動テスト（M-28）
  - ファイル: `src/game/config.py`, `src/main.py`, `models/FastSAM-s.onnx`

- [ ] T-118 （確認）受け入れと処理時間のやり直し
  - 担当者: 中嶋亮介
  - 担当モジュール: M1 vision
  - ブランチ: T-118-recheck-extraction
  - 対応: REQ-003（AC-003-2, AC-003-8, 変更案の AC-003-10）、NFR-001
  - 前提: T-117
  - 完了条件: テスト画像20枚で AC-003-2 の目視判定をやり直す（16枚以上で合格）。机の上の画像（`extraction_extra/`・`extraction_camera/`）で AC-003-10 を確かめる。処理時間を NFR-001-2 の PC で計測する（T-088 と同じ方法）。結果を docs/reviews/acceptance_review.md に記録する
  - 確認方法: 目視、計測、手動テスト（M-28）
  - ファイル: `docs/reviews/acceptance_review.md`

## 手動テスト項目
| No | 対応 AC | 操作 | 期待結果 | Windows | macOS |
|----|---------|------|----------|---------|-------|
| M-24 | AC-005-4, AC-005-7, AC-004-5 | 同じ物体を近く（画面いっぱい）と遠く（画面の1/4程度）から撮り、選択画面とゲーム画面で見比べる。細長い物体も撮る | 近くから撮ったほうが大きい。どの物体も長さが土台の幅の約4割（180px）以下で、画面の中で大きすぎない | | |
| M-25 | AC-003-1, AC-003-5, AC-003-6 | メガネケース・絵本を、実際に遊ぶ机の上で（手が写る場合も含めて）撮影する | 選択画面にその物体の候補が出る | | |
| M-28 | AC-003-1, AC-003-5（変更案）, NFR-001-1 | 実際のカメラで、机の上に筆箱・財布・消しゴム・メガネケース・イヤホンケースを並べ、手が写る状態も含めて撮影する | 置いた物体がそれぞれ1つの候補として選択画面に出る。手・机・画面の端で切れた物が候補にほとんど出ない。撮影の確定から選択画面まで5秒以内 | | |

## 変更履歴
| バージョン | 日付 | 変更内容 |
|------------|------|----------|
| v0.1 | 2026-12-08 | 初版。CR-002 の T-097〜T-099・M-24、CR-003 の T-100〜T-104・M-25 を追加 |
| v0.2 | 2026-12-08 | マージ済みの T-097（PR #111）・T-098（PR #112）を完了 [x] にした。対応する requirements.md・design.md のバージョンを CR-002 の反映後（v1.2・v0.7）に更新 |
| v0.3 | 2026-12-08 | CR-003 の検証（T-104）を完了 [x] にした。A 案を採用しないため T-101〜T-103 を取り下げた。FastSAM-s を主軸にした B' 案のタスク T-109〜T-116 と手動テスト M-27 を追加した（ID は tasks_m3.md の T-108・M-26 の続き）。T-109 は正式採用の前、T-110 以降は正式採用と仕様への反映の後に行う |
| v0.4 | 2026-12-08 | マージ済みの T-100（PR #116）を完了 [x] にした。CR-003 の承認と仕様への反映（requirements.md v1.4・design.md v0.8）に合わせ、T-111 を完了 [x] にした（口頭の報告）。CR-003 のタスクの ID が、ほかの文書で使われていた ID と重なっていたため付け直した（T-109〜T-116 → T-111〜T-118、M-27 → M-28）。T-109・M-27 は tasks.md（盤面の表示）、T-110 は tasks_m3.md（CR-004 の検証）で使われている。change_requests.md の CR-003 の中の参照も合わせて直した |
| v0.5 | 2026-12-08 | マージ済みの T-112〜T-117（PR #121〜#123、#125〜#127）を完了 [x] にした。T-116・T-117 は伊藤優希の了承を得て中嶋亮介が行ったことと、T-117 の手動テスト M-28 の結果が未記録であることを書き添えた |
| v0.6 | 2026-12-16 | 題名のアプリ名を「Pictower」にした（requirements.md v1.11、TBD-22） |
