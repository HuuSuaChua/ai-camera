import json
import os
from typing import Any

import cv2
import numpy as np


FACE_DETECTOR_MODEL = os.getenv(
    "FACE_DETECTOR_MODEL",
    "models/face_detection_yunet_2023mar.onnx",
)
FACE_RECOGNIZER_MODEL = os.getenv(
    "FACE_RECOGNIZER_MODEL",
    "models/face_recognition_sface_2021dec.onnx",
)


def _detector():
    if not os.path.exists(FACE_DETECTOR_MODEL):
        raise FileNotFoundError(FACE_DETECTOR_MODEL)
    return cv2.FaceDetectorYN.create(
        FACE_DETECTOR_MODEL,
        "",
        (320, 320),
        0.7,
        0.3,
        5000,
    )


def _recognizer():
    if not os.path.exists(FACE_RECOGNIZER_MODEL):
        raise FileNotFoundError(FACE_RECOGNIZER_MODEL)
    return cv2.FaceRecognizerSF.create(FACE_RECOGNIZER_MODEL, "")


def _largest_face(image: np.ndarray) -> np.ndarray | None:
    detector = _detector()
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda face: float(face[2] * face[3]))


def embedding_from_image(image: np.ndarray) -> list[float]:
    face = _largest_face(image)
    if face is None:
        raise ValueError("Ảnh không có khuôn mặt rõ ràng")
    recognizer = _recognizer()
    aligned = recognizer.alignCrop(image, face)
    feature = recognizer.feature(aligned)
    return feature.reshape(-1).astype(float).tolist()


def embedding_from_person_crop(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> list[float] | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        return None
    try:
        return embedding_from_image(crop)
    except (FileNotFoundError, ValueError, cv2.error):
        return None


def load_profiles(api_result: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    profiles = []
    for profile in api_result.get("data", []):
        encoding = profile.get("face_encoding")
        if encoding:
            profiles.append((profile["name"], np.asarray(encoding, dtype=np.float32)))
    return profiles


def recognize_embedding(
    embedding: list[float] | None,
    profiles: list[tuple[str, np.ndarray]],
    threshold: float = 0.363,
) -> str:
    if embedding is None or not profiles:
        return "Người lạ"
    recognizer = _recognizer()
    current = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    best_name = "Người lạ"
    best_score = threshold
    for name, known in profiles:
        score = float(recognizer.match(current, known.reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE))
        if score > best_score:
            best_name = name
            best_score = score
    return best_name
