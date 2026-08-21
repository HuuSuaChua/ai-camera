import cv2
import os
import time
import json
import math
import numpy as np
import requests
import threading
from datetime import datetime
from urllib.parse import quote, urlsplit, urlunsplit

from ultralytics import YOLO
from services.face_service import (
    embedding_from_person_crop,
    load_profiles,
    recognize_embedding,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

# YOLO pose model keeps detecting a person when their body becomes horizontal.
MODEL_PATH = "yolo11n-pose.pt"

# AI API
AI_API_URL = os.getenv(
    "AI_API_URL",
    "http://127.0.0.1:8000"
)

# Camera command file
CAMERA_COMMAND_FILE = "camera_command.txt"

# AI status file
AI_STATUS_FILE = "ai_status.json"

# Local camera
LOCAL_CAMERA_INDEX = 0

# YOLO
CONFIDENCE = 0.25

# Processing device
DEVICE = "cpu"

# Camera resolution
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Fall detection
FALL_CONFIRM_FRAMES = 5

# Person tracking distance
MAX_TRACK_DISTANCE = 120

# Person track timeout
TRACK_TIMEOUT = 3.0

# Save fall images
SAVE_FALL_IMAGE = True

FALL_IMAGE_DIR = "fall_events"

os.makedirs(
    FALL_IMAGE_DIR,
    exist_ok=True
)


# ==========================================================
# COLORS
# ==========================================================

GREEN = (0, 255, 0)

BLUE = (255, 0, 0)

RED = (0, 0, 255)

YELLOW = (0, 255, 255)

WHITE = (255, 255, 255)

BLACK = (0, 0, 0)

ORANGE = (0, 165, 255)


# ==========================================================
# GLOBAL STATE
# ==========================================================

current_camera = None

current_camera_id = ""

current_camera_name = ""

current_camera_mode = "NONE"

camera_online = False

last_command = None

fall_events = []

detected_people = []

person_tracks = {}

next_person_id = 1

state_lock = threading.Lock()

last_status_publish = 0.0
known_faces = []
known_faces_loaded_at = 0.0


# ==========================================================
# LOAD YOLO
# ==========================================================

print("=" * 60)

print("LOADING YOLO MODEL")

print("=" * 60)

try:

    model = YOLO(MODEL_PATH)

except Exception as error:

    print(
        "[ERROR] Không load được YOLO:",
        error
    )

    raise


print("[OK] YOLO model loaded")

print()


# ==========================================================
# CAMERA CLASS
# ==========================================================

class CameraManager:

    def __init__(
        self,
        camera_id,
        source,
        name="Camera",
        is_local=False
    ):

        self.camera_id = camera_id

        self.source = source

        self.name = name

        self.is_local = is_local

        self.capture = None

        self.connected = False


    # ======================================================
    # CONNECT
    # ======================================================

    def connect(self):

        print()

        print(
            f"[CAMERA] Connecting: "
            f"{self.name}"
        )

        print(
            f"[CAMERA] Source: "
            f"{self.source}"
        )


        try:

            if self.capture is not None:

                self.capture.release()

                self.capture = None


            self.capture = cv2.VideoCapture(
                self.source
            )


            self.capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                FRAME_WIDTH
            )

            self.capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                FRAME_HEIGHT
            )


            # RTSP buffer nhỏ hơn
            if not self.is_local:

                self.capture.set(
                    cv2.CAP_PROP_BUFFERSIZE,
                    1
                )


            if not self.capture.isOpened():

                print(
                    "[CAMERA] Không mở được camera"
                )

                self.connected = False

                return False


            # Test frame

            ret, frame = self.capture.read()


            if not ret or frame is None:

                print(
                    "[CAMERA] Không đọc được frame"
                )

                self.capture.release()

                self.capture = None

                self.connected = False

                return False


            self.connected = True


            print(
                f"[CAMERA] Connected: "
                f"{self.name}"
            )


            return True


        except Exception as error:

            print(
                "[CAMERA] Connect error:",
                error
            )

            self.connected = False

            return False


    # ======================================================
    # READ FRAME
    # ======================================================

    def read(self):

        if self.capture is None:

            return False, None


        ret, frame = self.capture.read()


        if not ret:

            self.connected = False

            return False, None


        return True, frame


    # ======================================================
    # RELEASE
    # ======================================================

    def release(self):

        try:

            if self.capture is not None:

                self.capture.release()

        except Exception:

            pass


        self.capture = None

        self.connected = False


# ==========================================================
# API HELPERS
# ==========================================================

def get_api_cameras():

    """
    Lấy danh sách camera an ninh từ backend.

    Backend dự kiến:

    GET /api/cameras

    Response:

    {
        "data": [
            {
                "camera_id": "CAM-01",
                "name": "Camera phòng khách",
                "rtsp_url": "rtsp://...",
                "is_active": true,
                "is_online": true
            }
        ]
    }
    """

    try:

        response = requests.get(
            f"{AI_API_URL}/api/cameras",
            timeout=5
        )


        if response.status_code != 200:

            print(
                "[API] GET cameras:",
                response.status_code
            )

            return []


        result = response.json()


        if isinstance(result, dict):

            return result.get(
                "data",
                []
            )


        if isinstance(result, list):

            return result


        return []


    except Exception as error:

        print(
            "[API] Không lấy được camera:",
            error
        )

        return []


# ==========================================================
# GET SECURITY CAMERA BY ID
# ==========================================================

def get_security_camera(
    camera_id
):

    cameras = get_api_cameras()


    for camera in cameras:

        if str(
            camera.get("camera_id", "")
        ) == str(camera_id):

            return camera


    return None


def load_known_faces():
    global known_faces
    global known_faces_loaded_at

    now = time.time()
    if now - known_faces_loaded_at < 5:
        return known_faces

    try:
        response = requests.get(f"{AI_API_URL}/api/persons", timeout=3)
        response.raise_for_status()
        profiles = response.json().get("data", [])
        known_faces = load_profiles(response.json())
        known_faces_loaded_at = now
    except Exception as error:
        print("[FACE] Không tải được hồ sơ khuôn mặt:", error)

    return known_faces


def recognize_person(frame, bbox):
    embedding = embedding_from_person_crop(frame, bbox)
    return recognize_embedding(embedding, load_known_faces())


# ==========================================================
# CONNECT LOCAL CAMERA
# ==========================================================

def create_local_camera():

    return CameraManager(

        camera_id="LOCAL-01",

        source=LOCAL_CAMERA_INDEX,

        name="Camera máy tính",

        is_local=True

    )


# ==========================================================
# CONNECT SECURITY CAMERA
# ==========================================================

def create_security_camera(
    camera_id
):

    camera = get_security_camera(
        camera_id
    )


    if camera is None:

        print(
            f"[SECURITY] Không tìm thấy "
            f"camera {camera_id}"
        )

        return None


    rtsp_url = camera.get(
        "rtsp_url"
    )


    if not rtsp_url:

        print(
            f"[SECURITY] Camera "
            f"{camera_id} chưa có RTSP URL"
        )

        return None

    username = camera.get("username")
    password = camera.get("password")
    parsed_url = urlsplit(rtsp_url)
    if username and not parsed_url.username and parsed_url.hostname:
        credentials = quote(str(username), safe="")
        if password is not None:
            credentials += f":{quote(str(password), safe='')}"
        host = parsed_url.hostname
        if parsed_url.port:
            host += f":{parsed_url.port}"
        rtsp_url = urlunsplit((
            parsed_url.scheme,
            f"{credentials}@{host}",
            parsed_url.path,
            parsed_url.query,
            parsed_url.fragment,
        ))


    name = camera.get(
        "name",
        camera_id
    )


    return CameraManager(

        camera_id=camera_id,

        source=rtsp_url,

        name=name,

        is_local=False

    )


# ==========================================================
# AUTO CONNECT
# ==========================================================

def auto_connect_camera():

    """
    AUTO:

    1. Tìm camera an ninh đang online.
    2. Kết nối camera đầu tiên.
    3. Nếu thất bại -> camera laptop.
    """

    print()

    print(
        "[AUTO] Đang tìm camera an ninh..."
    )


    cameras = get_api_cameras()


    # ------------------------------------------------------
    # SECURITY CAMERA
    # ------------------------------------------------------

    for camera in cameras:

        is_active = camera.get(
            "is_active",
            True
        )

        is_online = camera.get(
            "is_online",
            True
        )


        if not is_active:

            continue


        if not is_online:

            continue


        camera_id = camera.get(
            "camera_id"
        )


        if not camera_id:

            continue


        security_camera = (
            create_security_camera(
                camera_id
            )
        )


        if security_camera is None:

            continue


        if security_camera.connect():

            print(
                "[AUTO] Đã kết nối "
                "camera an ninh"
            )

            return security_camera


    # ------------------------------------------------------
    # LOCAL CAMERA
    # ------------------------------------------------------

    print(
        "[AUTO] Không có camera an ninh."
    )

    print(
        "[AUTO] Chuyển sang camera máy tính."
    )


    local_camera = (
        create_local_camera()
    )


    if local_camera.connect():

        return local_camera


    print(
        "[AUTO] Không kết nối được "
        "camera nào."
    )


    return None


# ==========================================================
# CAMERA COMMAND
# ==========================================================

def read_camera_command():

    """
    Đọc command do Web gửi.

    Ví dụ:

    AUTO|

    LOCAL|0

    SECURITY|CAM-01
    """

    if not os.path.exists(
        CAMERA_COMMAND_FILE
    ):

        return None, None


    try:

        with open(
            CAMERA_COMMAND_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            content = file.read().strip()


        if not content:

            return None, None


        parts = content.split(
            "|",
            1
        )


        source = (
            parts[0]
            .strip()
            .upper()
        )


        camera_id = None


        if len(parts) > 1:

            camera_id = (
                parts[1]
                .strip()
            )


            if camera_id == "":

                camera_id = None


        return source, camera_id


    except Exception as error:

        print(
            "[COMMAND] Read error:",
            error
        )

        return None, None


# ==========================================================
# CLEAR CAMERA COMMAND
# ==========================================================

def clear_camera_command():

    try:

        if os.path.exists(
            CAMERA_COMMAND_FILE
        ):

            os.remove(
                CAMERA_COMMAND_FILE
            )

    except Exception as error:

        print(
            "[COMMAND] Clear error:",
            error
        )


# ==========================================================
# SWITCH CAMERA
# ==========================================================

def switch_camera(
    source,
    camera_id=None
):

    global current_camera

    global current_camera_id

    global current_camera_name

    global current_camera_mode

    global camera_online


    print()

    print("=" * 60)

    print(
        "[CAMERA SWITCH]"
    )

    print(
        f"Source: {source}"
    )

    print(
        f"Camera ID: {camera_id}"
    )

    print("=" * 60)


    # ======================================================
    # AUTO
    # ======================================================

    if source == "AUTO":

        new_camera = (
            auto_connect_camera()
        )


        if new_camera is not None:

            if current_camera is not None:

                current_camera.release()


            current_camera = (
                new_camera
            )

            current_camera_id = (
                new_camera.camera_id
            )

            current_camera_name = (
                new_camera.name
            )

            current_camera_mode = (
                "SECURITY"
                if not new_camera.is_local
                else "LOCAL"
            )

            camera_online = True

            return True


        camera_online = False

        return False


    # ======================================================
    # LOCAL
    # ======================================================

    if source == "LOCAL":

        new_camera = (
            create_local_camera()
        )


        if new_camera.connect():

            if current_camera is not None:

                current_camera.release()


            current_camera = (
                new_camera
            )

            current_camera_id = (
                new_camera.camera_id
            )

            current_camera_name = (
                new_camera.name
            )

            current_camera_mode = (
                "LOCAL"
            )

            camera_online = True

            return True


        camera_online = False

        return False


    # ======================================================
    # SECURITY
    # ======================================================

    if source == "SECURITY":

        if not camera_id:

            print(
                "[SECURITY] Thiếu camera_id"
            )

            return False


        new_camera = (
            create_security_camera(
                camera_id
            )
        )


        if new_camera is None:

            return False


        if new_camera.connect():

            if current_camera is not None:

                current_camera.release()


            current_camera = (
                new_camera
            )

            current_camera_id = (
                new_camera.camera_id
            )

            current_camera_name = (
                new_camera.name
            )

            current_camera_mode = (
                "SECURITY"
            )

            camera_online = True

            return True


        return False


    print(
        f"[CAMERA] Source không hợp lệ: "
        f"{source}"
    )


    return False


# ==========================================================
# TRACK CENTER
# ==========================================================

def center_of_box(
    x1,
    y1,
    x2,
    y2
):

    return (

        (x1 + x2) // 2,

        (y1 + y2) // 2

    )


# ==========================================================
# DISTANCE
# ==========================================================

def calculate_distance(
    point1,
    point2
):

    dx = point1[0] - point2[0]

    dy = point1[1] - point2[1]


    return (
        dx * dx +
        dy * dy
    ) ** 0.5


# ==========================================================
# CREATE PERSON TRACK
# ==========================================================

def create_person_track(
    center,
    bbox
):

    global next_person_id


    person_id = (
        next_person_id
    )

    next_person_id += 1


    person_tracks[
        person_id
    ] = {

        "center": center,

        "bbox": bbox,

        "last_seen": time.time(),

        "fall_frames": 0,

        "fall_alerted": False,

        "previous_center": center,

        "previous_width":
            bbox[2] - bbox[0],

        "previous_height":
            bbox[3] - bbox[1],

    }


    return person_id


# ==========================================================
# UPDATE PERSON TRACK
# ==========================================================

def update_person_track(
    center,
    bbox
):

    now = time.time()


    # ------------------------------------------------------
    # Find nearest person
    # ------------------------------------------------------

    best_id = None

    best_distance = float("inf")


    for person_id, track in list(
        person_tracks.items()
    ):

        if (
            now -
            track["last_seen"]
        ) > TRACK_TIMEOUT:

            del person_tracks[
                person_id
            ]

            continue


        distance = calculate_distance(

            center,

            track["center"]

        )


        if (
            distance <
            best_distance
            and
            distance <
            MAX_TRACK_DISTANCE
        ):

            best_distance = distance

            best_id = person_id


    # ------------------------------------------------------
    # Existing person
    # ------------------------------------------------------

    if best_id is not None:

        track = person_tracks[
            best_id
        ]


        track[
            "previous_center"
        ] = track[
            "center"
        ]


        track[
            "previous_width"
        ] = (
            track["bbox"][2]
            -
            track["bbox"][0]
        )


        track[
            "previous_height"
        ] = (
            track["bbox"][3]
            -
            track["bbox"][1]
        )


        track[
            "center"
        ] = center


        track[
            "bbox"
        ] = bbox


        track[
            "last_seen"
        ] = now


        return best_id


    # ------------------------------------------------------
    # New person
    # ------------------------------------------------------

    return create_person_track(
        center,
        bbox
    )


# ==========================================================
# FALL DETECTION
# ==========================================================

def detect_fall(
    person_id,
    bbox,
    keypoints=None
):

    """
    Heuristic phát hiện khả năng ngã.

    Ý tưởng:

    - Người bình thường thường có bbox cao hơn rộng.
    - Khi nằm/ngã, bbox thường chuyển sang rộng hơn cao.
    - Theo dõi nhiều frame liên tiếp để tránh báo động
      do một frame bất thường.
    """

    track = person_tracks.get(
        person_id
    )


    if track is None:

        return False, 0.0


    x1, y1, x2, y2 = bbox


    width = max(
        1,
        x2 - x1
    )


    height = max(
        1,
        y2 - y1
    )


    aspect_ratio = (
        width / height
    )


    # ------------------------------------------------------
    # Center movement
    # ------------------------------------------------------

    previous_center = track[
        "previous_center"
    ]

    current_center = track[
        "center"
    ]


    vertical_movement = (
        current_center[1]
        -
        previous_center[1]
    )


    # ------------------------------------------------------
    # Width / height change
    # ------------------------------------------------------

    previous_width = max(
        1,
        track["previous_width"]
    )


    previous_height = max(
        1,
        track["previous_height"]
    )


    height_change = (
        height /
        previous_height
    )


    width_change = (
        width /
        previous_width
    )


    # ======================================================
    # FALL CONDITIONS
    # ======================================================

    horizontal_body = (
        aspect_ratio > 1.15
    )


    sudden_height_change = (
        height_change < 0.75
    )


    body_widened = (
        width_change > 1.15
    )


    downward_motion = (
        vertical_movement > 8
    )

    # COCO pose indices: shoulders 5/6 and hips 11/12.
    torso_tilt = 0.0
    if keypoints is not None and len(keypoints) > 12:
        shoulder_points = keypoints[5:7]
        hip_points = keypoints[11:13]
        if (
            shoulder_points.shape == (2, 2)
            and hip_points.shape == (2, 2)
            and (shoulder_points > 0).all()
            and (hip_points > 0).all()
            and not np.isnan(shoulder_points).any()
            and not np.isnan(hip_points).any()
        ):
            shoulder_center = shoulder_points.mean(axis=0)
            hip_center = hip_points.mean(axis=0)
            torso_dx = abs(float(hip_center[0] - shoulder_center[0]))
            torso_dy = abs(float(hip_center[1] - shoulder_center[1]))
            torso_tilt = math.degrees(
                math.atan2(torso_dx, max(torso_dy, 1.0))
            )

    tilted_torso = torso_tilt >= 45
    strongly_horizontal = aspect_ratio >= 1.35


    # ------------------------------------------------------
    # Calculate score
    # ------------------------------------------------------

    score = 0.0


    if horizontal_body:

        score += 0.25

    if strongly_horizontal:

        score += 0.20

    if tilted_torso:

        score += 0.30


    if sudden_height_change:

        score += 0.20


    if body_widened:

        score += 0.15


    if downward_motion:

        score += 0.20


    # ------------------------------------------------------
    # Confirm fall over several frames
    # ------------------------------------------------------

    possible_fall = score >= 0.60


    if possible_fall:

        track[
            "fall_frames"
        ] += 1

    else:

        # giảm từ từ thay vì reset ngay
        track[
            "fall_frames"
        ] = max(
            0,
            track[
                "fall_frames"
            ] - 1
        )


    confirmed = (
        track[
            "fall_frames"
        ]
        >= FALL_CONFIRM_FRAMES
    )


    return confirmed, score


# ==========================================================
# SAVE FALL IMAGE
# ==========================================================

def save_fall_image(
    frame,
    person_id,
    score
):

    if not SAVE_FALL_IMAGE:

        return None


    try:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )


        filename = (
            f"fall_"
            f"{timestamp}_"
            f"person_{person_id}_"
            f"{int(score * 100)}.jpg"
        )


        path = os.path.join(
            FALL_IMAGE_DIR,
            filename
        )


        cv2.imwrite(
            path,
            frame
        )


        return path


    except Exception as error:

        print(
            "[FALL] Save image error:",
            error
        )

        return None


# ==========================================================
# FALL EVENT
# ==========================================================

def create_fall_event(
    frame,
    person_id,
    score
):

    global fall_events


    timestamp = datetime.now().isoformat()


    image_path = save_fall_image(
        frame,
        person_id,
        score
    )


    event = {

        "person_id": person_id,

        "score": round(
            score,
            3
        ),

        "timestamp": timestamp,

        "camera_id":
            current_camera_id,

        "camera_name":
            current_camera_name,

        "image":
            image_path,

    }


    fall_events.append(
        event
    )

    try:
        requests.post(
            f"{AI_API_URL}/api/events/fall",
            json=event,
            timeout=2,
        )
    except Exception as error:
        print("[API] Không gửi được fall event:", error)


    # Chỉ giữ 50 sự kiện gần nhất

    if len(fall_events) > 50:

        fall_events = (
            fall_events[-50:]
        )


    print()

    print(
        "!" * 60
    )

    print(
        "!!! FALL DETECTED !!!"
    )

    print(
        f"Person ID: {person_id}"
    )

    print(
        f"Score: {score:.0%}"
    )

    print(
        f"Camera: {current_camera_name}"
    )

    print(
        f"Time: {timestamp}"
    )

    print(
        "!" * 60
    )

    print()


    return event


# ==========================================================
# UPDATE STATUS FILE
# ==========================================================

def write_status(
    person_count,
    object_count,
    fps
):

    global last_status_publish

    data = {

        "camera_id":
            current_camera_id,

        "camera_name":
            current_camera_name,

        "camera_mode":
            current_camera_mode,

        "camera_online":
            camera_online,

        "persons":
            person_count,

        "objects":
            object_count,

        "fps":
            round(
                fps,
                2
            ),

        "fall_events":
            len(fall_events),

        "updated_at":
            datetime.now().isoformat(),

        "people":
            detected_people,

    }


    try:

        temp_file = (
            AI_STATUS_FILE +
            ".tmp"
        )


        with open(
            temp_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )


        os.replace(
            temp_file,
            AI_STATUS_FILE
        )

        now = time.time()
        if now - last_status_publish >= 1:
            last_status_publish = now
            requests.post(
                f"{AI_API_URL}/api/camera/status",
                json={
                    "event": "camera_status",
                    "camera_id": current_camera_id,
                    "persons": int(person_count),
                    "objects": int(object_count),
                    "fps": float(fps),
                    "camera_online": bool(camera_online),
                    "people": detected_people,
                },
                timeout=1,
            )


    except Exception as error:

        print(
            "[STATUS] Write error:",
            error
        )


# ==========================================================
# DRAW INFORMATION PANEL
# ==========================================================

def draw_information_panel(
    frame,
    person_count,
    object_count,
    fps,
    fall_count
):

    height, width = (
        frame.shape[:2]
    )


    panel_height = 180


    overlay = frame.copy()


    cv2.rectangle(

        overlay,

        (10, 10),

        (360, panel_height),

        BLACK,

        -1

    )


    # Transparency

    cv2.addWeighted(

        overlay,

        0.75,

        frame,

        0.25,

        0,

        frame

    )


    cv2.putText(

        frame,

        f"Camera: {current_camera_name}",

        (20, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        WHITE,

        2

    )


    cv2.putText(

        frame,

        f"Mode: {current_camera_mode}",

        (20, 68),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        YELLOW,

        2

    )


    cv2.putText(

        frame,

        f"Persons: {person_count}",

        (20, 96),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        GREEN,

        2

    )


    cv2.putText(

        frame,

        f"Objects: {object_count}",

        (20, 124),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        BLUE,

        2

    )


    cv2.putText(

        frame,

        f"FPS: {fps:.1f}",

        (20, 152),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        WHITE,

        2

    )


    cv2.putText(

        frame,

        f"Falls: {fall_count}",

        (200, 152),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        RED,

        2

    )


# ==========================================================
# DRAW FALL WARNING
# ==========================================================

def draw_fall_warning(
    frame,
    person_id,
    score,
    bbox
):

    x1, y1, x2, y2 = bbox


    # Outer box

    cv2.rectangle(

        frame,

        (x1, y1),

        (x2, y2),

        RED,

        4

    )


    # Warning background

    label = (
        f"FALL - "
        f"Person {person_id} "
        f"{score:.0%}"
    )


    label_width = (
        len(label) * 10
    )


    label_y = max(
        35,
        y1 - 10
    )


    cv2.rectangle(

        frame,

        (x1, label_y - 30),

        (
            x1 + label_width,
            label_y
        ),

        RED,

        -1

    )


    cv2.putText(

        frame,

        label,

        (
            x1 + 5,
            label_y - 8
        ),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.6,

        WHITE,

        2

    )


# ==========================================================
# CLEAN OLD TRACKS
# ==========================================================

def cleanup_tracks():

    now = time.time()


    for person_id in list(
        person_tracks.keys()
    ):

        if (
            now -
            person_tracks[
                person_id
            ][
                "last_seen"
            ]
        ) > TRACK_TIMEOUT:

            del person_tracks[
                person_id
            ]


# ==========================================================
# PROCESS YOLO
# ==========================================================

def process_frame(
    frame
):

    global fall_events

    global detected_people


    person_count = 0

    object_count = 0

    detected_people = []


    results = model.predict(

        source=frame,

        device=DEVICE,

        conf=CONFIDENCE,

        imgsz=960,

        verbose=False

    )


    result = results[0]


    if result.boxes is None:

        return (
            frame,
            person_count,
            object_count
        )


    pose_points = None
    if result.keypoints is not None:
        pose_points = result.keypoints.xy.cpu().numpy()

    for box_index, box in enumerate(result.boxes):

        # --------------------------------------------------
        # BBOX
        # --------------------------------------------------

        x1, y1, x2, y2 = map(

            int,

            box.xyxy[
                0
            ].tolist()

        )


        # --------------------------------------------------
        # CONFIDENCE
        # --------------------------------------------------

        confidence = float(
            box.conf[0]
        )


        # --------------------------------------------------
        # CLASS
        # --------------------------------------------------

        class_id = int(
            box.cls[0]
        )


        class_name = (
            model.names[
                class_id
            ]
        )


        # --------------------------------------------------
        # PERSON
        # --------------------------------------------------

        if class_name == "person":

            person_count += 1


            width = (
                x2 - x1
            )


            height = (
                y2 - y1
            )


            center = (
                (x1 + x2) // 2,
                (y1 + y2) // 2
            )


            bbox = (
                x1,
                y1,
                x2,
                y2
            )


            person_id = (
                update_person_track(
                    center,
                    bbox
                )
            )

            current_keypoints = None
            if pose_points is not None and box_index < len(pose_points):
                current_keypoints = pose_points[box_index]

            person_name = recognize_person(frame, bbox)

            is_fall, fall_score = (
                detect_fall(
                    person_id,
                    bbox,
                    current_keypoints
                )
            )

            detected_people.append({
                "person_id": person_id,
                "name": person_name,
                "confidence": round(confidence, 3),
                "bbox": [x1, y1, x2, y2],
                "status": "fall" if is_fall else "normal",
                "fall_score": round(fall_score, 3),
            })

            # ----------------------------------------------
            # PERSON COLOR
            # ----------------------------------------------

            if is_fall:

                box_color = RED

            else:

                box_color = GREEN


            # ----------------------------------------------
            # PERSON LABEL
            # ----------------------------------------------

            label = (

                f"Person "
                f"ID:{person_id} "
                f"{person_name} "
                f"{confidence:.0%}"

            )


            # ----------------------------------------------
            # DRAW PERSON
            # ----------------------------------------------

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                box_color,

                2

            )


            # ----------------------------------------------
            # LABEL BACKGROUND
            # ----------------------------------------------

            cv2.rectangle(

                frame,

                (x1, max(0, y1 - 30)),

                (
                    x1 + 230,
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
                    max(
                        20,
                        y1 - 8
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                WHITE,

                2

            )


            # ----------------------------------------------
            # DIMENSIONS
            # ----------------------------------------------

            dimension_text = (

                f"{width}x{height}"

            )


            cv2.putText(

                frame,

                dimension_text,

                (
                    x1,
                    min(
                        frame.shape[0] - 5,
                        y2 + 20
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                box_color,

                1

            )


            # ----------------------------------------------
            # FALL
            # ----------------------------------------------

            if is_fall:

                track = person_tracks[
                    person_id
                ]


                if not track[
                    "fall_alerted"
                ]:

                    create_fall_event(

                        frame,

                        person_id,

                        fall_score

                    )


                    track[
                        "fall_alerted"
                    ] = True


                draw_fall_warning(

                    frame,

                    person_id,

                    fall_score,

                    bbox

                )


            else:

                # Cho phép cảnh báo lại sau khi
                # người trở lại trạng thái bình thường

                track = person_tracks.get(
                    person_id
                )


                if track is not None:

                    if (
                        track[
                            "fall_frames"
                        ] == 0
                    ):

                        track[
                            "fall_alerted"
                        ] = False


        # --------------------------------------------------
        # OBJECT
        # --------------------------------------------------

        else:

            object_count += 1


            # Cell phone nổi bật hơn

            if class_name == "cell phone":

                box_color = ORANGE

            else:

                box_color = BLUE


            label = (

                f"{class_name} "
                f"{confidence:.0%}"

            )


            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                box_color,

                2

            )


            # Label

            label_width = max(

                120,

                len(label) * 10

            )


            cv2.rectangle(

                frame,

                (
                    x1,
                    max(
                        0,
                        y1 - 28
                    )
                ),

                (
                    x1 + label_width,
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
                    max(
                        20,
                        y1 - 7
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                WHITE,

                2

            )


    cleanup_tracks()


    return (

        frame,

        person_count,

        object_count

    )


# ==========================================================
# CAMERA CONNECTION MONITOR
# ==========================================================

def try_reconnect():

    global current_camera

    global camera_online


    if current_camera is None:

        return False


    print(
        "[CAMERA] Trying reconnect..."
    )


    current_camera.release()


    time.sleep(1)


    if current_camera_mode == "LOCAL":

        new_camera = (
            create_local_camera()
        )

    elif current_camera_mode == "SECURITY":

        new_camera = (
            create_security_camera(
                current_camera_id
            )
        )

    else:

        new_camera = (
            auto_connect_camera()
        )


    if new_camera is not None:

        if new_camera.connect():

            current_camera = (
                new_camera
            )

            camera_online = True

            print(
                "[CAMERA] Reconnected"
            )

            return True


    camera_online = False

    return False


# ==========================================================
# STARTUP
# ==========================================================

def startup():

    global current_camera

    global current_camera_id

    global current_camera_name

    global current_camera_mode

    global camera_online


    print()

    print("=" * 70)

    print(
        "AI CAMERA - FALL DETECTION V3"
    )

    print("=" * 70)

    print(
        f"AI API: {AI_API_URL}"
    )

    print(
        f"YOLO: {MODEL_PATH}"
    )

    print(
        f"Device: {DEVICE}"
    )

    print("=" * 70)

    print()


    # ------------------------------------------------------
    # AUTO CONNECT
    # ------------------------------------------------------

    new_camera = (
        auto_connect_camera()
    )


    if new_camera is not None:

        current_camera = (
            new_camera
        )

        current_camera_id = (
            new_camera.camera_id
        )

        current_camera_name = (
            new_camera.name
        )

        current_camera_mode = (

            "SECURITY"

            if not new_camera.is_local

            else "LOCAL"

        )

        camera_online = True


    else:

        print(
            "[STARTUP] Không có camera."
        )

        camera_online = False


# ==========================================================
# MAIN
# ==========================================================

def main():

    global current_camera

    global camera_online


    startup()


    prev_time = 0

    reconnect_time = 0


    while True:

        # ==================================================
        # CHECK WEB COMMAND
        # ==================================================

        command, command_camera_id = (
            read_camera_command()
        )


        if command:

            success = switch_camera(

                command,

                command_camera_id

            )


            if success:

                print(
                    "[WEB] Chuyển camera thành công"
                )

            else:

                print(
                    "[WEB] Không thể chuyển camera"
                )


            clear_camera_command()


        # ==================================================
        # NO CAMERA
        # ==================================================

        if current_camera is None:

            now = time.time()


            if (
                now -
                reconnect_time
            ) > 5:

                reconnect_time = now


                print(
                    "[CAMERA] Chưa có camera."
                )


                # thử AUTO

                if switch_camera(
                    "AUTO"
                ):

                    continue


            # Hiển thị màn hình đen

            blank = (
                720,
                1280,
                3
            )


            frame = (
                __import__(
                    "numpy"
                ).zeros(
                    blank,
                    dtype=
                    __import__(
                        "numpy"
                    ).uint8
                )
            )


            cv2.putText(

                frame,

                "NO CAMERA",

                (500, 350),

                cv2.FONT_HERSHEY_SIMPLEX,

                2,

                RED,

                4

            )


            cv2.imshow(
                "AI Camera - Fall Detection",
                frame
            )


            key = (
                cv2.waitKey(1)
                & 0xFF
            )


            if key == ord("q"):

                break


            continue


        # ==================================================
        # READ CAMERA
        # ==================================================

        ret, frame = (
            current_camera.read()
        )


        if not ret:

            print(
                "[CAMERA] Mất kết nối:"
                f" {current_camera_name}"
            )


            camera_online = False


            # ------------------------------------------------
            # Nếu camera an ninh lỗi:
            # AUTO -> fallback local
            # ------------------------------------------------

            if current_camera_mode == "SECURITY":

                print(
                    "[AUTO] Camera an ninh lỗi."
                )

                print(
                    "[AUTO] Chuyển sang camera máy tính."
                )


                if switch_camera(
                    "LOCAL"
                ):

                    continue


            # ------------------------------------------------
            # Nếu local lỗi
            # ------------------------------------------------

            if (
                time.time()
                -
                reconnect_time
            ) > 5:

                reconnect_time = time.time()


                if try_reconnect():

                    continue


            time.sleep(
                0.1
            )

            continue


        camera_online = True


        # ==================================================
        # FPS
        # ==================================================

        current_time = time.time()


        fps = (

            1 /
            (
                current_time -
                prev_time
            )

            if prev_time != 0

            else 0

        )


        prev_time = current_time


        # ==================================================
        # YOLO
        # ==================================================

        try:

            (

                annotated_frame,

                person_count,

                object_count

            ) = process_frame(
                frame
            )


        except Exception as error:

            print(
                "[YOLO] Error:",
                error
            )


            annotated_frame = frame

            person_count = 0

            object_count = 0


        # ==================================================
        # INFORMATION PANEL
        # ==================================================

        draw_information_panel(

            annotated_frame,

            person_count,

            object_count,

            fps,

            len(fall_events)

        )


        # ==================================================
        # WRITE STATUS
        # ==================================================

        write_status(

            person_count,

            object_count,

            fps

        )


        # ==================================================
        # DISPLAY
        # ==================================================

        cv2.imshow(

            "AI Camera - Fall Detection",

            annotated_frame

        )


        # ==================================================
        # KEYBOARD
        # ==================================================

        key = (
            cv2.waitKey(1)
            & 0xFF
        )


        # Q = quit

        if key == ord("q"):

            break


        # A = AUTO

        elif key == ord("a"):

            switch_camera(
                "AUTO"
            )


        # L = LOCAL

        elif key == ord("l"):

            switch_camera(
                "LOCAL"
            )


    # ======================================================
    # CLEANUP
    # ======================================================

    print()

    print(
        "[SYSTEM] Shutting down..."
    )


    if current_camera is not None:

        current_camera.release()


    cv2.destroyAllWindows()


    print(
        "[SYSTEM] Stopped."
    )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()