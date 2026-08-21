import cv2
from ultralytics import YOLO


# ==========================================================
# LOAD MODEL
# ==========================================================

model = YOLO("yolo11n-pose.pt")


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
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Khong doc duoc frame")
        break


    # ======================================================
    # POSE DETECTION
    # ======================================================

    results = model.predict(
        source=frame,
        device="cpu",
        conf=0.5,
        verbose=False
    )

    result = results[0]


    # ======================================================
    # GET KEYPOINTS
    # ======================================================

    if result.keypoints is not None:

        keypoints = result.keypoints.xy

        keypoint_conf = result.keypoints.conf


        # ==================================================
        # EACH PERSON
        # ==================================================

        for person_index, person in enumerate(keypoints):

            print(
                f"\n===== PERSON {person_index + 1} ====="
            )


            # ----------------------------------------------
            # IMPORTANT KEYPOINTS
            # ----------------------------------------------

            nose = person[0]

            left_shoulder = person[5]
            right_shoulder = person[6]

            left_hip = person[11]
            right_hip = person[12]

            left_knee = person[13]
            right_knee = person[14]

            left_ankle = person[15]
            right_ankle = person[16]


            # ----------------------------------------------
            # PRINT COORDINATES
            # ----------------------------------------------

            print("Nose:", nose.tolist())

            print(
                "Left Shoulder:",
                left_shoulder.tolist()
            )

            print(
                "Right Shoulder:",
                right_shoulder.tolist()
            )

            print(
                "Left Hip:",
                left_hip.tolist()
            )

            print(
                "Right Hip:",
                right_hip.tolist()
            )

            print(
                "Left Knee:",
                left_knee.tolist()
            )

            print(
                "Right Knee:",
                right_knee.tolist()
            )

            print(
                "Left Ankle:",
                left_ankle.tolist()
            )

            print(
                "Right Ankle:",
                right_ankle.tolist()
            )


    # ======================================================
    # DRAW
    # ======================================================

    annotated_frame = result.plot()


    # ======================================================
    # DISPLAY
    # ======================================================

    cv2.imshow(
        "AI Camera - Pose Estimation",
        annotated_frame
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