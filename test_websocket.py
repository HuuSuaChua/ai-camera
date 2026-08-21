import asyncio
import websockets


async def test():

    uri = "ws://127.0.0.1:8000/ws"


    async with websockets.connect(uri) as websocket:

        print(
            "WebSocket connected"
        )


        while True:

            message = await websocket.recv()

            print(
                "EVENT:",
                message
            )


asyncio.run(
    test()
)