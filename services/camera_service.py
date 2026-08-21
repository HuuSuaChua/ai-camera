import cv2


# ==========================================================
# TEST CAMERA
# ==========================================================

def test_camera_connection(

    rtsp_url: str

):

    cap = cv2.VideoCapture(

        rtsp_url,

        cv2.CAP_FFMPEG

    )


    cap.set(

        cv2.CAP_PROP_BUFFERSIZE,

        1

    )


    if not cap.isOpened():

        return {

            "success": False,

            "message":
                "Không kết nối được camera"

        }


    ret, frame = cap.read()


    cap.release()


    if not ret or frame is None:

        return {

            "success": False,

            "message":
                "Camera kết nối được nhưng không đọc được hình ảnh"

        }


    height, width = frame.shape[:2]


    return {

        "success": True,

        "message":
            "Kết nối camera thành công",

        "width": width,

        "height": height

    }