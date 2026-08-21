import cv2
import math
import time
from ultralytics import YOLO


# ==========================================================
# CONFIG
# ==========================================================

MODEL_PATH = "yolo11n-pose.pt"

CONFIDENCE = 0.5


# ----------------------------------------------------------
# Góc thân người
# ----------------------------------------------------------

STANDING_ANGLE = 60
SITTING_ANGLE = 40
LYING_ANGLE = 30


# ----------------------------------------------------------
# Aspect Ratio
# ----------------------------------------------------------

LYING_RATIO = 1.3


# ----------------------------------------------------------
# Fall Detection
# ----------------------------------------------------------

FALL_ANGLE = 35
FALL_RATIO = 1.3

FALL_CONFIRM_FRAMES = 10


# ----------------------------------------------------------
# Movement
# ----------------------------------------------------------

MOVEMENT_THRESHOLD = 35


# ----------------------------------------------------------
# Giữ trạng thái nằm
# ----------------------------------------------------------

LYING_TIME_THRESHOLD = 2.0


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


cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


# ==========================================================
# PERSON HISTORY
# ==========================================================

person_history = {}


# ==========================================================
# FUNCTIONS
# ==========================================================

def calculate_angle(p1, p2):

    dx = p2[0] - p1[0]

    dy = p2[1] - p1[1]

    angle = math.degrees(
        math.atan2(
            abs(dy),
            abs(dx)
        )
    )

    return angle


def distance(p1, p2):

    return math.sqrt(
        (p2[0] - p1[0]) ** 2
        +
        (p2[1] - p1[1]) ** 2
    )


# ==========================================================
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Khong doc duoc frame")

        break


    # ======================================================
    # YOLO POSE + TRACKING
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
    # PROCESS PERSON
    # ======================================================

    if (
        result.boxes is not None
        and result.keypoints is not None
    ):

        boxes = result.boxes

        keypoints = result.keypoints.xy


        for index, box in enumerate(boxes):

            # =================================================
            # CLASS
            # =================================================

            class_id = int(box.cls[0])

            class_name = model.names[class_id]


            if class_name != "person":

                continue


            # =================================================
            # TRACK ID
            # =================================================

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
            # CENTER
            # =================================================

            center_x = (x1 + x2) / 2

            center_y = (y1 + y2) / 2


            # =================================================
            # KEYPOINT
            # =================================================

            person = keypoints[index]


            # -------------------------------------------------
            # SHOULDER
            # -------------------------------------------------

            left_shoulder = person[5]

            right_shoulder = person[6]


            # -------------------------------------------------
            # HIP
            # -------------------------------------------------

            left_hip = person[11]

            right_hip = person[12]


            # =================================================
            # SHOULDER CENTER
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
            # HIP CENTER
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

            aspect_ratio = (
                width /
                max(height, 1)
            )


            # =================================================
            # CREATE HISTORY
            # =================================================

            if track_id not in person_history:

                person_history[track_id] = {

                    "previous_x": center_x,

                    "previous_y": center_y,

                    "fall_counter": 0,

                    "lying_since": None,

                    "previous_angle": body_angle,

                    "state": "NORMAL"
                }


            history = person_history[track_id]


            # =================================================
            # MOVEMENT
            # =================================================

            movement = distance(

                (
                    history["previous_x"],
                    history["previous_y"]
                ),

                (
                    center_x,
                    center_y
                )
            )


            # =================================================
            # ANGLE CHANGE
            # =================================================

            angle_change = abs(

                body_angle
                -
                history["previous_angle"]
            )


            # =================================================
            # SAVE CURRENT DATA
            # =================================================

            history["previous_x"] = center_x

            history["previous_y"] = center_y

            history["previous_angle"] = body_angle


            # =================================================
            # DETECT LYING
            # =================================================

            is_lying = (

                body_angle < LYING_ANGLE

                and

                aspect_ratio > LYING_RATIO
            )


            # =================================================
            # DETECT SITTING
            # =================================================

            is_sitting = (

                body_angle >= LYING_ANGLE

                and

                body_angle < SITTING_ANGLE

                and

                aspect_ratio < LYING_RATIO
            )


            # =================================================
            # FALL MOVEMENT
            # =================================================

            fast_movement = (

                movement
                >
                MOVEMENT_THRESHOLD
            )


            fast_angle_change = (

                angle_change
                >
                20
            )


            # =================================================
            # FALL SCORE
            # =================================================

            fall_score = 0


            if is_lying:

                fall_score += 2


            if aspect_ratio > FALL_RATIO:

                fall_score += 1


            if body_angle < FALL_ANGLE:

                fall_score += 1


            if fast_movement:

                fall_score += 1


            if fast_angle_change:

                fall_score += 1


            # =================================================
            # LYING TIMER
            # =================================================

            if is_lying:

                if history["lying_since"] is None:

                    history["lying_since"] = time.time()

            else:

                history["lying_since"] = None


            lying_duration = 0


            if history["lying_since"] is not None:

                lying_duration = (
                    time.time()
                    -
                    history["lying_since"]
                )


            # =================================================
            # DETERMINE STATE
            # =================================================

            if (

                fall_score >= 4

                and

                lying_duration >= LYING_TIME_THRESHOLD

            ):

                history["fall_counter"] += 1


            else:

                history["fall_counter"] = max(

                    history["fall_counter"] - 1,

                    0
                )


            # =================================================
            # FALL CONFIRMED
            # =================================================

            if (

                history["fall_counter"]
                >= FALL_CONFIRM_FRAMES

            ):

                state = "FALL"


            elif is_lying:

                state = "LYING"


            elif is_sitting:

                state = "SITTING"


            else:

                state = "NORMAL"


            history["state"] = state


            # =================================================
            # COLOR
            # =================================================

            if state == "FALL":

                color = (
                    0,
                    0,
                    255
                )

            elif state == "LYING":

                color = (
                    0,
                    165,
                    255
                )

            elif state == "SITTING":

                color = (
                    255,
                    255,
                    0
                )

            else:

                color = (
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

                color,

                3
            )


            # =================================================
            # LABEL
            # =================================================

            label = (

                f"Person #{track_id} "
                f"{state}"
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

                color,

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
            # DEBUG INFORMATION
            # =================================================

            debug_text = (

                f"A:{body_angle:.0f} "
                f"R:{aspect_ratio:.1f} "
                f"M:{movement:.0f}"
            )


            cv2.putText(

                frame,

                debug_text,

                (
                    x1,
                    min(
                        frame.shape[0] - 15,
                        y2 + 20
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                color,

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

                color,

                3
            )


    # ======================================================
    # DISPLAY
    # ======================================================

    cv2.imshow(

        "AI Camera - Fall Detection V2",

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