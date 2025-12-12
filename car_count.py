import cv2
from ultralytics import YOLO

# Config
MODEL = "yolo11l.pt"
INPUT_VIDEO = "testVideo_short.mp4"
OUTPUT_VIDEO = "output_count_cars.mp4"

# Load Model
model = YOLO(MODEL)
cap = cv2.VideoCapture(INPUT_VIDEO)

# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define VideoWriter object to Save the Output Video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

# count num cars
class_counts = {
    'car': 0,
    'motorcycle': 0,
    'bus': 0,
    'truck': 0
}
CLASS_NAMES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck'
}
counted_ids = {} # set to store counted IDs
track_history = {} # store previous positions


# main loop (process each frame)
while True:
    ret, frame = cap.read() # ref (return): bool vales, if last frame -> ret is False
    if not ret:
        print("End of video stream.")
        break

    # tracking
    result = model.track(frame, classes=[2, 3, 5, 7], persist=True, tracker="bytetrack.yaml")
    annotated_frame = result[0].plot() # render results on the frame

    # set line position
    line_y = h // 2
    cv2.line(annotated_frame, (0, line_y), (w, line_y), (0, 255, 255), 2)

    # count logic
    if result[0].boxes.id is not None:
        boxes = result[0].boxes.xywh.cpu() # positionss
        track_ids = result[0].boxes.id.int().cpu().tolist() # track id
        class_ids = result[0].boxes.cls.int().cpu().tolist() # class id

        for box, track_id, class_id in zip(boxes, track_ids, class_ids):
            class_name = CLASS_NAMES.get(class_id)
            if not class_name:
                continue

            car_position_y = int(box[1])
            current_side = 'top' if car_position_y < line_y else 'down'
            # skip if counted
            if track_id in counted_ids:
                continue
            # check previous position
            if track_id in track_history:
                prev_side = track_history[track_id]

                if prev_side == 'top' and current_side == 'down':
                    class_counts[class_name] += 1
                    counted_ids[track_id] = class_name
            # for next frame, save & update position history
            track_history[track_id] = current_side

    # display
    total_count = sum(class_counts.values())    
    count_text = f"TOTAL: {total_count}"
    details_text = " | ".join([f"{k}: {v}" for k, v in class_counts.items()])
    
    cv2.putText(annotated_frame, count_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(annotated_frame, details_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow('YOLO11l Detection', annotated_frame)
    out.write(annotated_frame)

    # press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# done
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Processing done. Saved to {OUTPUT_VIDEO}")
