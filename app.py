import os
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Attendance System", page_icon="📸")

# ---------- Settings ----------
TZ = ZoneInfo("Asia/Kolkata")  # change if you are in another time zone
MODEL_DIR = "models"
DET_FILE = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
REC_FILE = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
REC_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
MATCH_THRESHOLD = 0.363  # cosine similarity; higher = stricter


# ---------- Load models (downloaded once) ----------
@st.cache_resource
def load_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for url, path in ((DET_URL, DET_FILE), (REC_URL, REC_FILE)):
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    detector = cv2.FaceDetectorYN.create(DET_FILE, "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(REC_FILE, "")
    return detector, recognizer


with st.spinner("Loading face models (first run takes a moment)..."):
    detector, recognizer = load_models()

# ---------- Session storage ----------
if "known" not in st.session_state:
    st.session_state.known = {}       # name -> face embedding
if "attendance" not in st.session_state:
    st.session_state.attendance = []  # list of {"Name", "Date", "Time"}


# ---------- Helper functions ----------
def read_image(file):
    data = np.frombuffer(file.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if w > 640:  # shrink big phone photos so it runs fast
        scale = 640 / w
        img = cv2.resize(img, (640, int(h * scale)))
    return img


def find_faces(img):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    return [] if faces is None else list(faces)


def get_embedding(img, face):
    aligned = recognizer.alignCrop(img, face)
    return recognizer.feature(aligned)


def best_match(embedding):
    best_name, best_score = None, -1.0
    for name, saved in st.session_state.known.items():
        score = recognizer.match(embedding, saved, cv2.FaceRecognizerSF_FR_COSINE)
        if score > best_score:
            best_name, best_score = name, score
    if best_score >= MATCH_THRESHOLD:
        return best_name, best_score
    return None, best_score


def mark_present(name):
    now = datetime.now(TZ)
    date = now.strftime("%Y-%m-%d")
    for row in st.session_state.attendance:
        if row["Name"] == name and row["Date"] == date:
            return False  # already marked today
    st.session_state.attendance.append(
        {"Name": name, "Date": date, "Time": now.strftime("%H:%M:%S")}
    )
    return True


# ---------- User interface ----------
st.title("📸 AI Attendance System")
st.caption("Register faces, then mark attendance with the camera. Only use photos of people who agreed.")

tab1, tab2, tab3 = st.tabs(["1. Register", "2. Mark attendance", "3. Records"])

# ----- Tab 1: Register -----
with tab1:
    name = st.text_input("Name")
    cam = st.camera_input("Take a clear, front-facing photo", key="reg_cam")
    upl = st.file_uploader(
        "...or upload a photo", type=["jpg", "jpeg", "png"], key="reg_upl"
    )

    if st.button("Register face"):
        file = cam if cam is not None else upl
        if not name.strip():
            st.error("Please enter a name.")
        elif file is None:
            st.error("Please take or upload a photo.")
        else:
            img = read_image(file)
            faces = find_faces(img)
            if len(faces) != 1:
                st.error(f"Found {len(faces)} faces. The photo must have exactly one face.")
            else:
                st.session_state.known[name.strip()] = get_embedding(img, faces[0])
                st.success(f"{name.strip()} registered.")

    if st.session_state.known:
        st.write("**Registered:** " + ", ".join(st.session_state.known.keys()))

# ----- Tab 2: Mark attendance -----
with tab2:
    if not st.session_state.known:
        st.info("Register at least one face in the first tab.")
    else:
        cam2 = st.camera_input("Look at the camera", key="att_cam")
        if cam2 is not None:
            img = read_image(cam2)
            faces = find_faces(img)

            if not faces:
                st.warning("No face found. Try better light and face the camera.")
            else:
                results = []
                for face in faces:  # compute everything before drawing
                    emb = get_embedding(img, face)
                    name_found, score = best_match(emb)
                    results.append((face, name_found))

                for face, name_found in results:
                    x, y, w, h = face[:4].astype(int)
                    color = (0, 200, 0) if name_found else (0, 0, 255)
                    label = name_found if name_found else "Unknown"
                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(img, label, (x, max(y - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    if name_found:
                        if mark_present(name_found):
                            st.success(f"{name_found} marked present ✅")
                        else:
                            st.info(f"{name_found} is already marked today.")
                    else:
                        st.warning("Unknown face, not marked.")

                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

# ----- Tab 3: Records -----
with tab3:
    if st.session_state.attendance:
        df = pd.DataFrame(st.session_state.attendance)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download attendance.csv",
            df.to_csv(index=False).encode("utf-8"),
            file_name="attendance.csv",
            mime="text/csv",
        )
        if st.button("Clear records"):
            st.session_state.attendance = []
            st.rerun()
    else:
        st.info("No attendance marked yet.")
