# Pictower

身の回りの物を PC のカメラで撮影し、切り抜いた形のまま交互に積み上げる、2人対戦のゲーム。
タワーを崩した人が負け。仕様は [docs/specs/requirements.md](docs/specs/requirements.md) を参照。

## 必要な環境

- Python 3.10 以上（動作確認: 3.14.1）
- Windows または macOS（PC 内蔵カメラを使う）
- ライブラリ（[requirements.txt](requirements.txt)）

| ライブラリ | 用途 | 動作を確認した版 |
|------------|------|------------------|
| opencv-python | カメラ、画像処理、ONNX モデルの推論（cv2.dnn） | 5.1.0.95 |
| numpy | 画像の配列計算 | 2.4.4 |
| PyQt5 | 画面（GUI） | 5.15.11 |
| pymunk | 2D 物理演算 | 7.4.0 |

学習済みモデル（`models/FastSAM-s.onnx`、`models/yolov8n-seg.onnx`）はリポジトリに含まれているので、別に用意する必要はない。
ultralytics・PyTorch はモデルを ONNX 形式に変換するときだけ使う開発用のライブラリで、アプリの実行には要らない（AGENTS.md）。

## インストール

リポジトリのいちばん上のフォルダで実行する。

macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows（PowerShell）:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **注意（Windows）:** 日本語などの英数字以外の文字を含むパスに仮想環境を作ると、PyQt5 が
> `Qt platform plugin "windows"` を見つけられずに起動できないことがある。
> そのときは、英数字だけのパス（例: `C:\work\pictower`）にリポジトリを置くか、仮想環境を作り直す。

## 起動

```sh
python -m src.main
```

- リポジトリのいちばん上のフォルダで実行する（`src` をパッケージとして読み込むため）。
- macOS では、初回にカメラの使用を許可する。許可の前に起動して映像が出ないときは、画面の「再試行」を押す。

## 操作

| 操作 | キー・マウス |
|------|--------------|
| 左右に動かす | ドラッグ、← →、A / D |
| 左に回す | Z / Q |
| 右に回す | X / E、ホイールの上 |
| 落とす | Space（30秒たつと自動で落ちる） |

## テスト

```sh
python -m unittest discover -s tests -v
```
