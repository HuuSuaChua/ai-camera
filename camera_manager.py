import cv2
import time


class CameraManager:

    def __init__(

        self,

        camera_id,

        source,

        is_local=False

    ):

        self.camera_id = camera_id

        self.source = source

        self.is_local = is_local

        self.cap = None

        self.connected = False

        self.last_connect_attempt = 0


    # ======================================================
    # CONNECT
    # ======================================================

    def connect(self):

        current_time = time.time()


        # --------------------------------------------------
        # tránh reconnect liên tục
        # --------------------------------------------------

        if (

            current_time -

            self.last_connect_attempt

            < 2

        ):

            return False


        self.last_connect_attempt = (

            current_time

        )


        self.release()


        print(

            f"[{self.camera_id}] "
            f"Connecting..."

        )


        # ==================================================
        # LOCAL CAMERA
        # ==================================================

        if self.is_local:

            try:

                camera_index = int(
                    self.source
                )

            except:

                camera_index = 0


            self.cap = cv2.VideoCapture(

                camera_index

            )


        # ==================================================
        # RTSP
        # ==================================================

        else:

            self.cap = cv2.VideoCapture(

                self.source,

                cv2.CAP_FFMPEG

            )


            self.cap.set(

                cv2.CAP_PROP_BUFFERSIZE,

                1

            )


        # ==================================================
        # CHECK
        # ==================================================

        if not self.cap.isOpened():

            print(

                f"[{self.camera_id}] "
                f"Connection failed"

            )

            self.connected = False

            return False


        # ==================================================
        # READ FIRST FRAME
        # ==================================================

        ret, frame = self.cap.read()


        if not ret or frame is None:

            print(

                f"[{self.camera_id}] "
                f"Cannot read frame"

            )

            self.release()

            return False


        self.connected = True


        print(

            f"[{self.camera_id}] "
            f"Connected"

        )


        print(

            f"[{self.camera_id}] "
            f"Resolution: "
            f"{frame.shape[1]}x"
            f"{frame.shape[0]}"

        )


        return True


    # ======================================================
    # READ
    # ======================================================

    def read(self):

        if self.cap is None:

            self.connected = False

            return False, None


        ret, frame = self.cap.read()


        if not ret or frame is None:

            self.connected = False

            return False, None


        return True, frame


    # ======================================================
    # RECONNECT
    # ======================================================

    def reconnect(self):

        print(

            f"[{self.camera_id}] "
            f"Reconnecting..."

        )


        return self.connect()


    # ======================================================
    # RELEASE
    # ======================================================

    def release(self):

        if self.cap is not None:

            try:

                self.cap.release()

            except Exception:

                pass


        self.cap = None

        self.connected = False


    # ======================================================
    # STATUS
    # ======================================================

    def is_connected(self):

        return self.connected