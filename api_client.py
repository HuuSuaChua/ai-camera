import requests


# ==========================================================
# FASTAPI
# ==========================================================

API_URL = "http://127.0.0.1:8000"


REQUEST_TIMEOUT = 5


# ==========================================================
# GET ACTIVE CAMERAS
# ==========================================================

def get_active_cameras():

    url = (

        f"{API_URL}"
        f"/api/cameras/active"

    )


    try:

        response = requests.get(

            url,

            timeout=REQUEST_TIMEOUT

        )


        if response.status_code != 200:

            print(

                "[API] Get cameras failed:",
                response.status_code

            )

            return []


        result = response.json()


        if not result.get(
            "success",
            False
        ):

            return []


        return result.get(

            "data",

            []

        )


    except requests.exceptions.ConnectionError:

        print(

            "[API] Không kết nối được FastAPI"

        )

        return []


    except requests.exceptions.Timeout:

        print(

            "[API] API timeout"

        )

        return []


    except Exception as error:

        print(

            "[API] Error:",

            error

        )

        return []


# ==========================================================
# SEND FALL EVENT
# ==========================================================

def send_fall_event(

    person_id,

    score,

    timestamp,

    image=None,

    camera_id="CAM-01"

):

    url = (

        f"{API_URL}"
        f"/api/events/fall"

    )


    data = {

        "person_id":
            int(person_id),

        "score":
            float(score),

        "timestamp":
            timestamp,

        "image":
            image,

        "camera_id":
            camera_id

    }


    try:

        response = requests.post(

            url,

            json=data,

            timeout=REQUEST_TIMEOUT

        )


        if response.status_code == 200:

            print(

                "[API] Fall event sent"

            )

            return True


        print(

            "[API] Fall event failed:",

            response.status_code

        )


        return False


    except Exception as error:

        print(

            "[API] Fall event error:",

            error

        )

        return False


# ==========================================================
# SEND CAMERA STATUS
# ==========================================================

def send_camera_status(

    persons,

    objects,

    fps,

    camera_id,

    camera_online

):

    url = (

        f"{API_URL}"
        f"/api/camera/status"

    )


    data = {

        "event":
            "camera_status",

        "camera_id":
            camera_id,

        "persons":
            int(persons),

        "objects":
            int(objects),

        "fps":
            float(fps),

        "camera_online":
            bool(camera_online)

    }


    try:

        response = requests.post(

            url,

            json=data,

            timeout=2

        )


        return response.status_code == 200


    except Exception:

        return False


# ==========================================================
# SEND LOCAL CAMERA STATUS
# ==========================================================

def send_local_camera_status(

    connected

):

    url = (

        f"{API_URL}"
        f"/api/local-camera/status"

    )


    data = {

        "camera_id":
            "LOCAL-01",

        "connected":
            bool(connected)

    }


    try:

        response = requests.post(

            url,

            json=data,

            timeout=2

        )


        return response.status_code == 200


    except Exception:

        return False