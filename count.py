import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ====== 設定 ======
WEIGHTS = "yolov8n.pt"     # 軽量でOK。精度優先なら s/m/l に変更
DEVICE  = "mps"            # Mac Apple Silicon。ダメなら "cpu"
CONF_TH = 0.3              # 検出の信頼度しきい値
IOU_TH  = 0.5              # （使わないが残置）NMS等の基準

# ★ここを 2,3,5,7 に拡張（車・バイク・バス・トラック）
COUNT_CLASSES = {2, 3, 5, 7}

LINE_MODE = "horizontal"   # "horizontal" or "vertical"
LINE_POS_RATIO = 0.5       # 画像中心に線（0.0~1.0の比率）
OUT_MP4 = "out_count.mp4"

# ====== 簡易トラッカー（IoUで近い箱に同じIDを割当て） ======
class SimpleTracker:
    def __init__(self, max_lost=30, iou_th=0.3):
        self.next_id = 1
        self.tracks = {}       # id -> {'bbox':(x1,y1,x2,y2), 'lost':int, 'counted':bool, 'last_centroid':(x,y)}
        self.max_lost = max_lost
        self.iou_th = iou_th

    @staticmethod
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter + 1e-6)

    def update(self, detections):
        # detections: list of (bbox, cls, conf)
        det_bboxes = [d[0] for d in detections]

        # 既存トラックと検出の対応付け
        assigned_track_ids = set()
        assigned_det_idx = set()

        # greedy matching
        for tid, t in list(self.tracks.items()):
            best_iou, best_j = 0.0, -1
            for j, bb in enumerate(det_bboxes):
                if j in assigned_det_idx:
                    continue
                iou = self.iou(t['bbox'], bb)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= self.iou_th and best_j >= 0:
                # 更新
                self.tracks[tid]['bbox'] = det_bboxes[best_j]
                self.tracks[tid]['lost'] = 0
                assigned_track_ids.add(tid)
                assigned_det_idx.add(best_j)
            else:
                self.tracks[tid]['lost'] += 1

        # 新規トラック作成
        for j, bb in enumerate(det_bboxes):
            if j in assigned_det_idx:
                continue
            tid = self.next_id
            self.next_id += 1
            cx = (bb[0] + bb[2]) / 2
            cy = (bb[1] + bb[3]) / 2
            self.tracks[tid] = {
                'bbox': bb,
                'lost': 0,
                'counted': False,
                'last_centroid': (cx, cy)
            }

        # 失踪トラック削除
        for tid in list(self.tracks.keys()):
            if self.tracks[tid]['lost'] > self.max_lost:
                del self.tracks[tid]

        return self.tracks

# ====== 線交差の判定 ======
def crossed_line(prev_c, curr_c, line_pos, mode="horizontal"):
    if mode == "horizontal":
        # yが line_pos をまたいだか
        return (
            (prev_c[1] < line_pos and curr_c[1] >= line_pos) or
            (prev_c[1] > line_pos and curr_c[1] <= line_pos)
        )
    else:
        # xが line_pos をまたいだか
        return (
            (prev_c[0] < line_pos and curr_c[0] >= line_pos) or
            (prev_c[0] > line_pos and curr_c[0] <= line_pos)
        )

def main(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None

    # 出力動画
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_MP4, fourcc, fps, (w, h))

    # 線の位置
    if LINE_MODE == "horizontal":
        line_pos = int(h * LINE_POS_RATIO)
        line_p1, line_p2 = (0, line_pos), (w, line_pos)
    else:
        line_pos = int(w * LINE_POS_RATIO)
        line_p1, line_p2 = (line_pos, 0), (line_pos, h)

    # YOLO
    model = YOLO(WEIGHTS)
    tracker = SimpleTracker(max_lost=30, iou_th=0.3)

    cumulative = 0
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
        dets = []
        for r in results:
            if r.boxes is None:
                continue
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, conf):
                if int(c) in COUNT_CLASSES:
                    dets.append(
                        ((float(x1), float(y1), float(x2), float(y2)), int(c), float(s))
                    )

        # 追跡更新
        tracks = tracker.update(dets)

        # 線交差チェック & 描画
        for tid, t in tracks.items():
            x1, y1, x2, y2 = t['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            curr_centroid = (cx, cy)
            prev_centroid = t.get('last_centroid', curr_centroid)

            # 線交差
            if not t['counted'] and crossed_line(prev_centroid, curr_centroid, line_pos, LINE_MODE):
                t['counted'] = True
                cumulative += 1

            # 更新
            t['last_centroid'] = curr_centroid

            # BBox とID
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {tid}", (int(x1), int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 3, (0, 255, 255), -1)

        # 線とカウント描画
        cv2.line(frame, line_p1, line_p2, (255, 0, 0), 2)
        cv2.putText(frame, f"Count: {cumulative}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        writer.write(frame)

        # 進捗（任意表示）
        if total_frames and frame_idx % 50 == 0:
            pct = 100.0 * frame_idx / total_frames
            print(f"{frame_idx}/{total_frames} ({pct:.1f}%)")

    cap.release()
    writer.release()
    print(f"Saved: {OUT_MP4}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vehicle_counter.py /path/to/input.mp4")
        sys.exit(1)
    main(sys.argv[1])