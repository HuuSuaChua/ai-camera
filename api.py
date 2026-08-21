from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    WebSocket,
    WebSocketDisconnect
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import File, Form, UploadFile

import asyncio
import json
import os
import cv2
import numpy as np
from datetime import datetime

from pydantic import BaseModel

from sqlalchemy.orm import Session

from database import (
    Base,
    engine,
    get_db
)

from models.camera import Camera
from models.person import Person
from services.face_service import embedding_from_image

from services.camera_service import (
    test_camera_connection
)

# ==========================================================
# CREATE DATABASE
# ==========================================================

Base.metadata.create_all(

    bind=engine

)


# ==========================================================
# FASTAPI
# ==========================================================

app = FastAPI(

    title="AI Camera API",

    version="1.0.0"

)

os.makedirs("fall_events", exist_ok=True)
app.mount("/fall_events", StaticFiles(directory="fall_events"), name="fall_events")
os.makedirs("person_faces", exist_ok=True)
app.mount("/person_faces", StaticFiles(directory="person_faces"), name="person_faces")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

websocket_clients: set[WebSocket] = set()
fall_events: list[dict] = []


async def broadcast(message: dict):
    disconnected = set()
    for client in websocket_clients:
        try:
            await client.send_json(message)
        except Exception:
            disconnected.add(client)
    websocket_clients.difference_update(disconnected)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    websocket_clients.add(websocket)
    try:
        if os.path.exists("ai_status.json"):
            with open("ai_status.json", "r", encoding="utf-8") as file:
                await websocket.send_json({
                    "event": "camera_status",
                    **json.load(file),
                })
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        websocket_clients.discard(websocket)

class CameraSourceRequest(BaseModel):

    source: str

    camera_id: str | None = None
# ==========================================================
# SCHEMA CREATE CAMERA
# ==========================================================

class CameraCreate(BaseModel):

    camera_id: str

    name: str

    ip_address: str

    port: int = 554

    username: str | None = None

    password: str | None = None

    protocol: str = "RTSP"

    rtsp_url: str

    location: str | None = None

    is_active: bool = True


# ==========================================================
# SCHEMA UPDATE
# ==========================================================

class CameraUpdate(BaseModel):

    name: str | None = None

    ip_address: str | None = None

    port: int | None = None

    username: str | None = None

    password: str | None = None

    protocol: str | None = None

    rtsp_url: str | None = None

    location: str | None = None

    is_active: bool | None = None


# ==========================================================
# FALL EVENT
# ==========================================================

class FallEvent(BaseModel):

    person_id: int

    score: float

    timestamp: str

    image: str | None = None

    camera_id: str = "CAM-01"


# ==========================================================
# CAMERA STATUS
# ==========================================================

class CameraStatus(BaseModel):

    event: str = "camera_status"

    camera_id: str

    persons: int

    objects: int

    fps: float

    camera_online: bool

    people: list[dict] = []


# ==========================================================
# LOCAL CAMERA STATUS
# ==========================================================

class LocalCameraStatus(BaseModel):

    camera_id: str = "LOCAL-01"

    connected: bool

class LocalCameraRequest(BaseModel):

    camera_index: int = 0
# ==========================================================
# ROOT
# ==========================================================
@app.post(
    "/api/local-camera/connect"
)
def local_camera_connect(
    data: LocalCameraRequest
):

    with open(
        "camera_command.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(

            f"LOCAL|"
            f"{data.camera_index}"

        )


    return {

        "success": True,

        "camera_id":
            "LOCAL-01",

        "camera_index":
            data.camera_index,

        "message":
            "Đã gửi yêu cầu kết nối camera máy tính"

    }


@app.post("/api/cameras/{camera_id}/connect")
def connect_security_camera(
    camera_id: str,
    db: Session = Depends(get_db)
):
    camera = db.query(Camera).filter(Camera.camera_id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Không tìm thấy camera")
    if not camera.is_active:
        raise HTTPException(status_code=400, detail="Camera đang bị vô hiệu hóa")

    with open("camera_command.txt", "w", encoding="utf-8") as file:
        file.write(f"SECURITY|{camera_id}")

    return {
        "success": True,
        "camera_id": camera_id,
        "message": "Đã gửi yêu cầu kết nối camera an ninh"
    }


@app.post("/api/camera/source")
def change_camera_source(
    data: CameraSourceRequest
):

    source = data.source.upper()


    if source not in [
        "AUTO",
        "LOCAL",
        "SECURITY"
    ]:

        raise HTTPException(

            status_code=400,

            detail=
                "Source không hợp lệ"

        )


    # ======================================================
    # Ở đây lưu command để fall_detector_v3.py đọc
    # ======================================================

    with open(
        "camera_command.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(

            f"{source}|"
            f"{data.camera_id or ''}"

        )


    return {

        "success": True,

        "source": source,

        "camera_id":
            data.camera_id

    }
@app.get("/")
def root():

    return {

        "success": True,

        "message":
            "AI Camera API is running"

    }


@app.post("/api/persons")
async def create_person(
    name: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    safe_name = "".join(
        character for character in name.strip() if character.isalnum() or character in "-_ "
    ).strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Tên không hợp lệ")

    content = await image.read()
    image_path = os.path.join("person_faces", f"{safe_name}_{int(datetime.now().timestamp())}.jpg")
    with open(image_path, "wb") as file:
        file.write(content)

    try:
        image_data = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image_data is None:
            raise ValueError("Ảnh không hợp lệ")
        encoding = embedding_from_image(image_data)
    except Exception as error:
        os.remove(image_path)
        raise HTTPException(status_code=400, detail=f"Không đọc được khuôn mặt: {error}")

    person = Person(
        name=name.strip(),
        image_path=f"/person_faces/{os.path.basename(image_path)}",
        face_encoding=json.dumps(encoding),
    )
    db.add(person)
    db.commit()
    db.refresh(person)
    return {"success": True, "data": {
        "id": person.id,
        "name": person.name,
        "image_path": person.image_path,
    }}


@app.get("/api/persons")
def get_persons(db: Session = Depends(get_db)):
    return {"success": True, "data": [
        {
            "id": person.id,
            "name": person.name,
            "image_path": person.image_path,
            "face_encoding": json.loads(person.face_encoding),
        }
        for person in db.query(Person).order_by(Person.name).all()
    ]}


@app.delete("/api/persons/{person_id}")
def delete_person(
    person_id: int,
    db: Session = Depends(get_db),
):
    person = db.query(Person).filter(Person.id == person_id).first()
    if not person:
        raise HTTPException(status_code=404, detail="Không tìm thấy người đã ghi nhớ")

    image_file = person.image_path.removeprefix("/person_faces/")
    image_path = os.path.join("person_faces", image_file)
    if os.path.isfile(image_path):
        os.remove(image_path)

    db.delete(person)
    db.commit()
    return {"success": True, "message": "Đã xóa người đã ghi nhớ"}


# ==========================================================
# GET ALL CAMERAS
# ==========================================================

@app.get("/api/cameras")
def get_cameras(

    db: Session = Depends(get_db)

):

    cameras = (

        db.query(Camera)

        .order_by(

            Camera.id.desc()

        )

        .all()

    )


    return {

        "success": True,

        "data": [

            {

                "id":
                    camera.id,

                "camera_id":
                    camera.camera_id,

                "name":
                    camera.name,

                "ip_address":
                    camera.ip_address,

                "port":
                    camera.port,

                "protocol":
                    camera.protocol,

                "rtsp_url":
                    camera.rtsp_url,

                "location":
                    camera.location,

                "is_active":
                    camera.is_active,

                "is_online":
                    camera.is_online,

                "created_at":
                    camera.created_at,

                "updated_at":
                    camera.updated_at

            }

            for camera in cameras

        ]

    }


# ==========================================================
# GET ACTIVE CAMERAS
# ==========================================================

@app.get("/api/cameras/active")
def get_active_cameras(

    db: Session = Depends(get_db)

):

    cameras = (

        db.query(Camera)

        .filter(

            Camera.is_active == True

        )

        .all()

    )


    return {

        "success": True,

        "data": [

            {

                "camera_id":
                    camera.camera_id,

                "name":
                    camera.name,

                "rtsp_url":
                    camera.rtsp_url,

                "location":
                    camera.location

            }

            for camera in cameras

        ]

    }


# ==========================================================
# CREATE CAMERA
# ==========================================================

@app.post("/api/cameras")
def create_camera(

    data: CameraCreate,

    db: Session = Depends(get_db)

):

    existing = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            data.camera_id

        )

        .first()

    )


    if existing:

        raise HTTPException(

            status_code=400,

            detail=
                "Camera ID đã tồn tại"

        )


    camera = Camera(

        camera_id=
            data.camera_id,

        name=
            data.name,

        ip_address=
            data.ip_address,

        port=
            data.port,

        username=
            data.username,

        password=
            data.password,

        protocol=
            data.protocol,

        rtsp_url=
            data.rtsp_url,

        location=
            data.location,

        is_active=
            data.is_active

    )


    db.add(camera)

    db.commit()

    db.refresh(camera)


    return {

        "success": True,

        "message":
            "Thêm camera thành công",

        "data": {

            "id":
                camera.id,

            "camera_id":
                camera.camera_id

        }

    }


# ==========================================================
# GET CAMERA
# ==========================================================

@app.get("/api/cameras/{camera_id}")
def get_camera(

    camera_id: str,

    db: Session = Depends(get_db)

):

    camera = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            camera_id

        )

        .first()

    )


    if not camera:

        raise HTTPException(

            status_code=404,

            detail=
                "Không tìm thấy camera"

        )


    return {

        "success": True,

        "data": {

            "id":
                camera.id,

            "camera_id":
                camera.camera_id,

            "name":
                camera.name,

            "ip_address":
                camera.ip_address,

            "port":
                camera.port,

            "username":
                camera.username,

            "protocol":
                camera.protocol,

            "rtsp_url":
                camera.rtsp_url,

            "location":
                camera.location,

            "is_active":
                camera.is_active,

            "is_online":
                camera.is_online

        }

    }


# ==========================================================
# UPDATE CAMERA
# ==========================================================

@app.put("/api/cameras/{camera_id}")
def update_camera(

    camera_id: str,

    data: CameraUpdate,

    db: Session = Depends(get_db)

):

    camera = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            camera_id

        )

        .first()

    )


    if not camera:

        raise HTTPException(

            status_code=404,

            detail=
                "Không tìm thấy camera"

        )


    update_data = data.model_dump(

        exclude_unset=True

    )


    for key, value in update_data.items():

        setattr(

            camera,

            key,

            value

        )


    db.commit()

    db.refresh(camera)


    return {

        "success": True,

        "message":
            "Cập nhật camera thành công"

    }


# ==========================================================
# DELETE CAMERA
# ==========================================================

@app.delete("/api/cameras/{camera_id}")
def delete_camera(

    camera_id: str,

    db: Session = Depends(get_db)

):

    camera = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            camera_id

        )

        .first()

    )


    if not camera:

        raise HTTPException(

            status_code=404,

            detail=
                "Không tìm thấy camera"

        )


    db.delete(camera)

    db.commit()


    return {

        "success": True,

        "message":
            "Xóa camera thành công"

    }


# ==========================================================
# TEST CAMERA
# ==========================================================

@app.post(
    "/api/cameras/{camera_id}/test"
)
def test_camera(

    camera_id: str,

    db: Session = Depends(get_db)

):

    camera = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            camera_id

        )

        .first()

    )


    if not camera:

        raise HTTPException(

            status_code=404,

            detail=
                "Không tìm thấy camera"

        )


    result = test_camera_connection(

        camera.rtsp_url

    )


    camera.is_online = (

        result["success"]

    )


    db.commit()


    return {

        "success":
            result["success"],

        "message":
            result["message"],

        "data":
            result

    }


# ==========================================================
# CAMERA STATUS
# ==========================================================

@app.post("/api/camera/status")
async def camera_status(

    data: CameraStatus,

    db: Session = Depends(get_db)

):

    camera = (

        db.query(Camera)

        .filter(

            Camera.camera_id ==
            data.camera_id

        )

        .first()

    )


    if camera:

        camera.is_online = (

            data.camera_online

        )

        db.commit()

    asyncio.create_task(broadcast(data.model_dump()))


    return {

        "success": True

    }


# ==========================================================
# LOCAL CAMERA STATUS
# ==========================================================

@app.post(
    "/api/local-camera/status"
)
def local_camera_status(

    data: LocalCameraStatus

):

    print(

        f"[LOCAL CAMERA] "
        f"connected={data.connected}"

    )


    return {

        "success": True

    }


# ==========================================================
# FALL EVENT
# ==========================================================

@app.post("/api/events/fall")
async def fall_event(

    data: FallEvent

):

    event = {
        "id": len(fall_events) + 1,
        "event": "fall",
        **data.model_dump(),
    }
    if event["image"]:
        image_path = str(event["image"]).replace("\\", "/")
        if image_path.startswith("fall_events/"):
            image_path = image_path[len("fall_events/"):]
        event["image"] = f"/fall_events/{image_path}"
    fall_events.insert(0, event)
    del fall_events[50:]

    print(
        ""
    )

    print(
        "================================"
    )

    print(
        "🚨 FALL EVENT"
    )

    print(
        f"Camera: "
        f"{data.camera_id}"
    )

    print(
        f"Person: "
        f"{data.person_id}"
    )

    print(
        f"Score: "
        f"{data.score}"
    )

    print(
        f"Time: "
        f"{data.timestamp}"
    )

    print(
        "================================"
    )

    await broadcast(event)


    return {

        "success": True,

        "message":
            "Fall event received"

    }


@app.get("/api/events")
def get_events():
    return {
        "success": True,
        "data": fall_events,
        "total": len(fall_events),
    }


@app.get("/api/dashboard/stats")
def get_dashboard_stats():
    return {
        "success": True,
        "data": {
            "falls": len(fall_events),
            "latest_event": fall_events[0] if fall_events else None,
        },
    }


@app.get("/api/camera/status")
def get_camera_status():
    if not os.path.exists("ai_status.json"):
        return {"success": True, "data": {
            "camera_id": "",
            "camera_online": False,
            "persons": 0,
            "objects": 0,
            "fps": 0,
            "people": [],
        }}

    try:
        with open("ai_status.json", "r", encoding="utf-8") as file:
            return {"success": True, "data": json.load(file)}
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=503, detail=f"Không đọc được trạng thái camera: {error}")