# Vehicle Counter YOLO

YOLOを使用した車両検出・カウントシステム

## 概要

このプロジェクトは、YOLO（You Only Look Once）物体検出モデルを使用して、動画内の車両を検出・追跡し、カウントするシステムです。

## 機能

- 動画からの車両検出
- リアルタイム車両カウント
- 検出結果の動画出力

## 必要な環境

- Python 3.8以上
- YOLO (YOLOv8 / YOLO11)

## インストール

```bash
pip install ultralytics opencv-python
```

## 使い方

### 車両検出

```bash
python car_detect.py
```

### 車両カウント

```bash
python car_count.py
```

## ファイル構成

- `car_detect.py`: 車両検出スクリプト
- `car_count.py`: 車両カウントスクリプト
- `detect.py`: 基本検出機能
- `count.py`: 基本カウント機能
- `sample.py`: サンプルコード
- `weights/`: YOLOモデルの重みファイル
- `input_videos/`: 入力動画フォルダ
- `output_videos/`: 出力動画フォルダ

## ライセンス

MIT License
