import sys
import cv2
import numpy as np
from ultralytics import YOLO

# ====== 設定 ======
WEIGHTS = "yolov8n.pt"     # 軽量でOK。精度優先なら s/m/l に変更
DEVICE  = "mps"            # Mac Apple Silicon。ダメなら "cpu"
CONF_TH = 0.3              # 検出の信頼度しきい値

# COCOクラスID: 2=car, 3=motorcycle, 5=bus, 7=truck
COUNT_CLASSES = {2, 3, 5, 7}

OUT_MP4 = "out_detect.mp4"


def main(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None

    # 出力動画設定
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_MP4, fourcc, fps, (w, h))

    # YOLOモデル読み込み
    model = YOLO(WEIGHTS)
    class_names = model.names  # クラスID→名前の辞書

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # 推論
        results = model.predict(
            source=frame,
            verbose=False,
            device=DEVICE,
            conf=CONF_TH
        )

        for r in results:
            if r.boxes is None:
                continue
            cls  = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()

            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, conf):
                c = int(c)
                if c not in COUNT_CLASSES:
                    continue

                # BBox 描画
                x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1_i, y1_i), (x2_i, y2_i), (0, 255, 0), 2)

                # ラベル（クラス名 + 信頼度）
                label = f"{class_names.get(c, str(c))} {s:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1_i, max(y1_i - 6, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        writer.write(frame)

        # 進捗（任意）
        if total_frames and frame_idx % 50 == 0:
            pct = 100.0 * frame_idx / total_frames
            print(f"{frame_idx}/{total_frames} ({pct:.1f}%)")

    cap.release()
    writer.release()
    print(f"Saved: {OUT_MP4}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vehicle_detection.py /path/to/input.mp4")
        sys.exit(1)
    main(sys.argv[1])