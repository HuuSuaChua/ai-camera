import cv2
import math
import time
from ultralytics import YOLO


# ==========================================================
# CONFIG
# ==========================================================

MODEL_PATH = "yolo11n-pose.pt"

CONFIDENCE = 0.5

# Góc thân người
FALL_ANGLE = 35

# Tỷ lệ width / height
FALL_ASPECT_RATIO = 1.2

# Số frame liên tiếp để xác nhận
FALL_CONFIRM_FRAMES = 8


# ==========================================================
# LOAD MODEL
# ==========================================================

model = YOLO(MODEL_PATH)


# ==========================================================
# CAMERA
# ==========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Khong mo duoc camera")
    exit()


cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# ==========================================================
# FUNCTIONS
# ==========================================================

def calculate_angle(p1, p2):
    """
    Tính góc của vector p1 -> p2
    so với phương ngang.
    """

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    angle = math.degrees(
        math.atan2(
            abs(dy),
            abs(dx)
        )
    )

    return angle


def calculate_distance(p1, p2):

    return math.sqrt(
        (p2[0] - p1[0]) ** 2 +
        (p2[1] - p1[1]) ** 2
    )


# ==========================================================
# FALL STATE
# ==========================================================

fall_counter = {}


# ==========================================================
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Khong doc duoc frame")

        break


    # ======================================================
    # YOLO POSE
    # ======================================================

    results = model.track(
        source=frame,
        device="cpu",
        conf=CONFIDENCE,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]


    # ======================================================
    # PERSON DETECTION
    # ======================================================

    if (
        result.boxes is not None
        and result.keypoints is not None
    ):

        boxes = result.boxes

        keypoints = result.keypoints.xy


        # ==================================================
        # EACH PERSON
        # ==================================================

        for index, box in enumerate(boxes):

            class_id = int(box.cls[0])

            class_name = model.names[class_id]


            # Chỉ xử lý person
            if class_name != "person":

                continue


            # =================================================
            # TRACK ID
            # =================================================

            track_id = None

            if box.id is not None:

                track_id = int(box.id[0])

            else:

                track_id = index


            # =================================================
            # BOUNDING BOX
            # =================================================

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )


            width = x2 - x1
            height = y2 - y1


            # =================================================
            # KEYPOINTS
            # =================================================

            person = keypoints[index]


            # Nose
            nose = person[0]


            # Shoulders
            left_shoulder = person[5]
            right_shoulder = person[6]


            # Hips
            left_hip = person[11]
            right_hip = person[12]


            # Knees
            left_knee = person[13]
            right_knee = person[14]


            # Ankles
            left_ankle = person[15]
            right_ankle = person[16]


            # =================================================
            # CENTER SHOULDER
            # =================================================

            shoulder_center = (
                (
                    left_shoulder[0].item()
                    +
                    right_shoulder[0].item()
                ) / 2,

                (
                    left_shoulder[1].item()
                    +
                    right_shoulder[1].item()
                ) / 2
            )


            # =================================================
            # CENTER HIP
            # =================================================

            hip_center = (
                (
                    left_hip[0].item()
                    +
                    right_hip[0].item()
                ) / 2,

                (
                    left_hip[1].item()
                    +
                    right_hip[1].item()
                ) / 2
            )


            # =================================================
            # BODY ANGLE
            # =================================================

            body_angle = calculate_angle(
                shoulder_center,
                hip_center
            )


            # =================================================
            # ASPECT RATIO
            # =================================================

            aspect_ratio = width / max(
                height,
                1
            )


            # =================================================
            # DETERMINE FALL CONDITION
            # =================================================

            horizontal_body = (
                body_angle < FALL_ANGLE
            )


            horizontal_box = (
                aspect_ratio > FALL_ASPECT_RATIO
            )


            # =================================================
            # FALL SCORE
            # =================================================

            score = 0


            if horizontal_body:

                score += 1


            if horizontal_box:

                score += 1


            # =================================================
            # FALL COUNTER
            # =================================================

            if score >= 2:

                fall_counter[track_id] = (
                    fall_counter.get(track_id, 0) + 1
                )

            else:

                fall_counter[track_id] = max(
                    fall_counter.get(track_id, 0) - 1,
                    0
                )


            # =================================================
            # FALL DETECTED
            # =================================================

            fall_detected = (
                fall_counter[track_id]
                >= FALL_CONFIRM_FRAMES
            )


            # =================================================
            # STATUS
            # =================================================

            if fall_detected:

                status = "FALL DETECTED"

                box_color = (
                    0,
                    0,
                    255
                )

            elif score >= 1:

                status = "POSSIBLE FALL"

                box_color = (
                    0,
                    165,
                    255
                )

            else:

                status = "NORMAL"

                box_color = (
                    0,
                    255,
                    0
                )


            # =================================================
            # DRAW PERSON BOX
            # =================================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                3
            )


            # =================================================
            # LABEL
            # =================================================

            label = (
                f"Person #{track_id} "
                f"{status}"
            )


            cv2.rectangle(
                frame,
                (
                    x1,
                    max(0, y1 - 35)
                ),
                (
                    x1 + 300,
                    y1
                ),
                box_color,
                -1
            )


            cv2.putText(
                frame,
                label,
                (
                    x1 + 5,
                    max(22, y1 - 10)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )


            # =================================================
            # BODY ANGLE
            # =================================================

            angle_text = (
                f"Angle: {body_angle:.1f}"
            )


            cv2.putText(
                frame,
                angle_text,
                (
                    x1,
                    min(
                        frame.shape[0] - 40,
                        y2 + 20
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2
            )


            # =================================================
            # ASPECT RATIO
            # =================================================

            ratio_text = (
                f"Ratio: {aspect_ratio:.2f}"
            )


            cv2.putText(
                frame,
                ratio_text,
                (
                    x1,
                    min(
                        frame.shape[0] - 15,
                        y2 + 40
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2
            )


            # =================================================
            # DRAW BODY LINE
            # =================================================

            cv2.line(
                frame,
                (
                    int(shoulder_center[0]),
                    int(shoulder_center[1])
                ),
                (
                    int(hip_center[0]),
                    int(hip_center[1])
                ),
                box_color,
                3
            )


    # ======================================================
    # DISPLAY
    # ======================================================

    cv2.imshow(
        "AI Camera - Fall Detection",
        frame
    )


    # ======================================================
    # QUIT
    # ======================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ==========================================================
# RELEASE
# ==========================================================

cap.release()

cv2.destroyAllWindows()