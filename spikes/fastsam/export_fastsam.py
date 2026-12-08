"""CR-003 B 案の検証用（T-104）: FastSAM-s を ONNX に変換する。

アプリ本体では使わない。リポジトリの外の独立した仮想環境（ultralytics 入り）で実行する。
    python3.12 -m venv <リポジトリ外>/fastsam-venv
    <リポジトリ外>/fastsam-venv/bin/pip install ultralytics onnx onnxslim
    <リポジトリ外>/fastsam-venv/bin/python export_fastsam.py
FastSAM-s.pt は ultralytics が github.com/ultralytics/assets（v8.3.0）から自動でダウンロードする。
"""
from ultralytics import FastSAM

model = FastSAM("FastSAM-s.pt")
print(model.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False))
