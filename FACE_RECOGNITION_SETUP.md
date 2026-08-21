# Face recognition setup on Windows

`face_recognition` was removed because it depends on `dlib`, which commonly fails to build on Python 3.14.

This project now uses OpenCV YuNet + SFace ONNX models. The models are stored in `models/` and the profiles are stored in SQLite.

The current machine only has Python 3.14. OpenCV does not provide a compatible contrib wheel for this interpreter, so install Python 3.12 x64 and create a dedicated environment:

```powershell
py -3.12 -m venv venv312
.\venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then run:

```powershell
python -m uvicorn api:app --host 0.0.0.0 --port 8000
python fall_detector_v3.py
```

Register a person with a clear front-facing photo. If the face does not match the saved profiles, the UI shows `Người lạ`.
