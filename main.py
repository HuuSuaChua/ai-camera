import cv2
import time
from ultralytics import YOLO


# ==========================================================
# 1. LOAD YOLO MODEL
# ==========================================================

model = YOLO("yolo11n.pt")


# ==========================================================
# 2. CAMERA
# ==========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Khong mo duoc camera")
    exit()


cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# ==========================================================
# 3. FPS
# ==========================================================

prev_time = 0


# ==========================================================
# 4. MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Khong doc duoc frame")
        break


    # ======================================================
    # FPS
    # ======================================================

    current_time = time.time()

    if prev_time != 0:
        fps = 1 / (current_time - prev_time)
    else:
        fps = 0

    prev_time = current_time


    # ======================================================
    # YOLO TRACKING
    # ======================================================

    results = model.track(
        source=frame,
        device="cpu",
        conf=0.5,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]


    # ======================================================
    # COUNTER
    # ======================================================

    person_count = 0
    object_count = 0


    # ======================================================
    # DETECT + TRACK
    # ======================================================

    if result.boxes is not None:

        for box in result.boxes:

            # ------------------------------------------------
            # Bounding Box
            # ------------------------------------------------

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )


            # ------------------------------------------------
            # Confidence
            # ------------------------------------------------

            confidence = float(box.conf[0])


            # ------------------------------------------------
            # Class ID
            # ------------------------------------------------

            class_id = int(box.cls[0])


            # ------------------------------------------------
            # Class Name
            # ------------------------------------------------

            class_name = model.names[class_id]


            # ------------------------------------------------
            # Tracking ID
            # ------------------------------------------------

            track_id = None

            if box.id is not None:
                track_id = int(box.id[0])


            # ------------------------------------------------
            # Width / Height
            # ------------------------------------------------

            width = x2 - x1
            height = y2 - y1


            # =================================================
            # PERSON
            # =================================================

            if class_name == "person":

                person_count += 1

                box_color = (0, 255, 0)

                if track_id is not None:

                    label = (
                        f"Person #{track_id} "
                        f"{confidence:.0%}"
                    )

                else:

                    label = (
                        f"Person "
                        f"{confidence:.0%}"
                    )


            # =================================================
            # OTHER OBJECT
            # =================================================

            else:

                object_count += 1

                box_color = (255, 0, 0)

                label = (
                    f"{class_name} "
                    f"{confidence:.0%}"
                )


            # =================================================
            # DRAW BOUNDING BOX
            # =================================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2
            )


            # =================================================
            # LABEL BACKGROUND
            # =================================================

            label_width = 250

            cv2.rectangle(
                frame,
                (x1, max(0, y1 - 30)),
                (
                    x1 + label_width,
                    y1
                ),
                box_color,
                -1
            )


            # =================================================
            # LABEL
            # =================================================

            cv2.putText(
                frame,
                label,
                (x1 + 5, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )


            # =================================================
            # OBJECT SIZE
            # =================================================

            info = f"{width} x {height}"

            cv2.putText(
                frame,
                info,
                (x1, min(frame.shape[0] - 10, y2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                1
            )


            # =================================================
            # CENTER POINT
            # =================================================

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            cv2.circle(
                frame,
                (center_x, center_y),
                4,
                box_color,
                -1
            )


    # =========================================================
    # INFORMATION PANEL
    # =========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (300, 125),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )


    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # =========================================================
    # DISPLAY
    # =========================================================

    cv2.imshow(
        "AI Camera - Tracking",
        frame
    )


    # =========================================================
    # KEYBOARD
    # =========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==========================================================
# RELEASE
# ==========================================================

cap.release()
cv2.destroyAllWindows()