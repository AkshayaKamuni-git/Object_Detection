from ultralytics import YOLO
import cv2

# Better model
model = YOLO("yolov8x.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# HD resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.4)

    annotated_frame = results[0].plot()

    small_frame = cv2.resize(annotated_frame, (800, 600))
    cv2.imshow("Advanced Object Detection", small_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()