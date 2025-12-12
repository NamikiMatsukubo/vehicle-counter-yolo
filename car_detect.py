import cv2
from ultralytics import YOLO

MODEL = "yolo11l.pt"
INPUT_VIDEO = "1578970-hd_1920_1080_25fps.mp4"
OUTPUT_VIDEO = "output_detect2.mp4"

model = YOLO(MODEL)
cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream.")
        break

    # result = model(frame, classes=[2, 3, 5, 7])
    result = model(frame, classes=[2])
    annotated_frame = result[0].plot()

    cv2.imshow('YOLO11l Detection', annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stop processing.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Processing done.")