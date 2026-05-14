import cv2
import json
import os
from datetime import datetime
from ultralytics import YOLO

# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = YOLO("runs/ppe_training/weights/best.pt")

# =========================================================
# CREATE OUTPUT FOLDERS
# =========================================================

os.makedirs("logs", exist_ok=True)
os.makedirs("violations", exist_ok=True)

# =========================================================
# OPEN WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(3, 1280)
cap.set(4, 720)

print("\n===================================")
print("PPE SAFETY MONITORING STARTED")
print("Press Q to Exit")
print("===================================\n")

# =========================================================
# CLASS NAMES
# =========================================================

# Change these according to your dataset classes
required_ppe = ["helmet", "vest", "gloves"]

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected")
        break

    # =====================================================
    # YOLO DETECTION
    # =====================================================

    results = model(frame, device=0)

    detected_items = []

    for r in results:

        boxes = r.boxes

        for box in boxes:

            # Get class ID
            cls = int(box.cls[0])

            # Get label
            label = model.names[cls]

            detected_items.append(label.lower())

            # Confidence
            conf = float(box.conf[0])

            # Bounding Box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw Box
            cv2.rectangle(frame,
                          (x1, y1),
                          (x2, y2),
                          (0, 255, 0),
                          2)

            # Label Text
            text = f"{label} {conf:.2f}"

            cv2.putText(frame,
                        text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2)

    # =====================================================
    # PPE STATUS CHECK
    # =====================================================

    helmet = "helmet" in detected_items
    vest = "vest" in detected_items
    gloves = "gloves" in detected_items

    violations = []

    if not helmet:
        violations.append("No Helmet")

    if not vest:
        violations.append("No Safety Vest")

    if not gloves:
        violations.append("No Gloves")

    # =====================================================
    # DATE & TIME
    # =====================================================

    now = datetime.now()

    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H-%M-%S")

    # =====================================================
    # JSON DATA
    # =====================================================

    data = {
        "worker_name": "Unknown",
        "date": current_date,
        "time": current_time,
        "helmet": helmet,
        "safety_vest": vest,
        "gloves": gloves,
        "violation": violations
    }

    # =====================================================
    # SAVE JSON LOG
    # =====================================================

    json_filename = f"logs/log_{current_time}.json"

    with open(json_filename, "w") as f:
        json.dump(data, f, indent=4)

    # =====================================================
    # SAVE VIOLATION IMAGE
    # =====================================================

    if len(violations) > 0:

        image_filename = f"violations/violation_{current_time}.jpg"

        cv2.imwrite(image_filename, frame)

        # Alert
        cv2.putText(frame,
                    "PPE VIOLATION DETECTED!",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

        print("\nALERT:", violations)

    else:

        cv2.putText(frame,
                    "ALL PPE DETECTED",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3)

    # =====================================================
    # DISPLAY DETECTED ITEMS
    # =====================================================

    cv2.putText(frame,
                f"Detected: {', '.join(detected_items)}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2)

    # =====================================================
    # SHOW WINDOW
    # =====================================================

    cv2.imshow("AI PPE Safety Monitoring", frame)

    # =====================================================
    # EXIT KEY
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================================================
# RELEASE
# =========================================================

cap.release()
cv2.destroyAllWindows()

print("\nSystem Closed Successfully")-----------------------------------------------------------*