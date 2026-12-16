# トレーサビリティ表: Pictower

- 作成日: 2026-12-08（CR-003 の反映で REQ-003 の行を記入。ほかの REQ の行は未記入）
- 対応: requirements.md v1.4 / design.md v0.8 / tasks.md v1.7・tasks_m1_m2.md v0.4

| REQ / NFR | AC | DES | タスク | 担当者 | テスト関数 / 手動テストNo | 変更要求 |
|-----------|----|-----|--------|--------|---------------------------|----------|
| REQ-001 | AC-001-1 | DES-001 | T-001 | | test_req_001_... | |
| REQ-003 | AC-003-5 | DES-003 | T-114, T-115 | 中嶋亮介 | `test_req_003_ac_003_5_*`（tests/test_vision.py） | CR-003 |
| REQ-003 | AC-003-6 | DES-003 | T-014〜T-016, T-114, T-115 | 中嶋亮介 | `test_req_003_ac_003_6_*`（tests/test_vision.py） | CR-003 |
| REQ-003 | AC-003-9 | DES-003, 3.3 FastSamParams | T-112〜T-115 | 中嶋亮介 | `test_req_003_ac_003_9_*`（tests/test_vision.py） | CR-003 |
| REQ-003 | AC-003-10 | DES-003 | T-111, T-118 | 中嶋亮介 | `test_req_003_ac_003_10_*`（tests/test_vision.py）、M-28 | CR-003 |
| REQ-003 | 備考（モデルファイル） | DES-017, 3.4 | T-116, T-117 | 伊藤優希 | `test_req_003_fastsam_*`（tests/test_game_config.py） | CR-003 |
| NFR-001 | NFR-001-1 | DES-003 | T-088, T-118 | 中嶋亮介 | 計測（docs/reviews/acceptance_review.md） | CR-003 |

## 抜け・食い違いの確認
- 対応するテストがない AC:
- どの REQ にも対応しないテスト・公開関数:
- 仕様と実装が食い違っている可能性がある箇所:
