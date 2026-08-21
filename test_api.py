import asyncio
import json
from urllib.request import Request, urlopen
import websockets


# ==========================================================
# CONFIG
# ==========================================================

API_URL = (
    "http://127.0.0.1:8000"
)


# ==========================================================
# TEST DATA
# ==========================================================

data = {

    "person_id": 1,

    "score": 0.95,

    "timestamp":
        "2026-08-20T09:30:00",

    "image": None,

    "camera_id":
        "CAM-01"

}


def post_fall_event():
    request = Request(
        f"{API_URL}/api/events/fall",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body)


# ==========================================================
# INTEGRATION TEST: POST -> WEBSOCKET
# ==========================================================

async def test_fall_notification():
    websocket_url = "ws://127.0.0.1:8000/ws"

    async with websockets.connect(websocket_url) as websocket:
        print("WebSocket connected")

        async def send_event():
            return await asyncio.to_thread(post_fall_event)

        status, response = await send_event()
        print("HTTP status:", status)
        print("HTTP response:", response)

        while True:
            message = json.loads(
                await asyncio.wait_for(websocket.recv(), timeout=5)
            )
            print("WebSocket event:", message)

            if (
                message.get("event") == "fall"
                and message.get("person_id") == data["person_id"]
            ):
                print("PASS: fall event reached WebSocket client")
                return


try:
    asyncio.run(test_fall_notification())
except Exception as error:
    print("FAIL:", error)
    raise