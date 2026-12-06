import streamlit as st
import cv2
import tempfile
import os
import time
import pandas as pd
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Guardian",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Smart Guardian")
st.caption("AI-assisted movement monitoring for human review")

st.info(
    "Smart Guardian identifies unusual movement patterns for review. "
    "It does not determine whether bullying, aggression or physical contact "
    "has occurred."
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FRAME_INTERVAL = 3
MAX_PROCESSED_FRAMES = 1800

MOVEMENT_THRESHOLD = 2.0
EVENT_COOLDOWN = 2.0

CONFIDENCE_THRESHOLD = 0.35

# --------------------------------------------------
# LOAD YOLO POSE MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolo26n-pose.pt")


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

def analyse_video(video_path, progress_bar):

    model = load_model()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("The uploaded video contains no readable frames.")

    frame_step = FRAME_INTERVAL

    frames_to_process = min(
        total_frames // frame_step + 1,
        MAX_PROCESSED_FRAMES
    )

    observations = []

    previous_positions = {}
    last_event_time = {}

    processed_frames = 0
    frame_number = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        if frame_number % frame_step != 0:
            frame_number += 1
            continue

        timestamp = frame_number / fps

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        if results and results[0].boxes is not None:

            boxes = results[0].boxes
            keypoints = results[0].keypoints

            if (
                boxes.id is not None
                and keypoints is not None
                and keypoints.xy is not None
                and keypoints.conf is not None
            ):

                track_ids = boxes.id.cpu().numpy().astype(int)
                person_boxes = boxes.xyxy.cpu().numpy()

                keypoint_xy = keypoints.xy.cpu().numpy()
                keypoint_conf = keypoints.conf.cpu().numpy()

                current_people = {}

                for i, person_id in enumerate(track_ids):

                    x1, y1, x2, y2 = person_boxes[i]

                    person_height = max(y2 - y1, 1)

                    # COCO keypoint IDs:
                    # 9 = left wrist
                    # 10 = right wrist

                    wrists = []

                    for wrist_id in [9, 10]:

                        wrist_x, wrist_y = keypoint_xy[i][wrist_id]

                        wrist_confidence = keypoint_conf[i][wrist_id]

                        if wrist_confidence >= CONFIDENCE_THRESHOLD:

                            wrists.append(
                                (float(wrist_x), float(wrist_y))
                            )

                    current_people[person_id] = {
                        "box": (x1, y1, x2, y2),
                        "height": person_height,
                        "wrists": wrists
                    }

                # ------------------------------------------
                # MOVEMENT ANALYSIS
                # ------------------------------------------

                for person_id, person in current_people.items():

                    for wrist_index, wrist in enumerate(person["wrists"]):

                        previous_key = (person_id, wrist_index)

                        if previous_key in previous_positions:

                            old_x, old_y, old_time = previous_positions[previous_key]

                            elapsed = timestamp - old_time

                            if elapsed > 0:

                                distance = np.sqrt(
                                    (wrist[0] - old_x) ** 2 +
                                    (wrist[1] - old_y) ** 2
                                )

                                # Normalise movement against body height
                                movement_speed = (
                                    distance / person["height"]
                                ) / elapsed

                                if movement_speed > MOVEMENT_THRESHOLD:

                                    # Check proximity to another person
                                    for other_id, other in current_people.items():

                                        if other_id == person_id:
                                            continue

                                        ox1, oy1, ox2, oy2 = other["box"]

                                        # Expand the other person's bounding box
                                        padding = 0.15 * other["height"]

                                        near_other_person = (
                                            ox1 - padding <= wrist[0] <= ox2 + padding
                                            and
                                            oy1 - padding <= wrist[1] <= oy2 + padding
                                        )

                                        if near_other_person:

                                            event_key = (
                                                person_id,
                                                other_id,
                                                wrist_index
                                            )

                                            previous_event = last_event_time.get(
                                                event_key, -100
                                            )

                                            if (
                                                timestamp - previous_event
                                                >= EVENT_COOLDOWN
                                            ):

                                                observations.append({
                                                    "Timestamp (seconds)": round(
                                                        timestamp, 2
                                                    ),
                                                    "Tracked Person": person_id,
                                                    "Nearby Person": other_id,
                                                    "Movement": (
                                                        "High wrist movement "
                                                        "near another person"
                                                    ),
                                                    "Movement Score": round(
                                                        float(movement_speed), 2
                                                    )
                                                })

                                                last_event_time[event_key] = timestamp

                        previous_positions[previous_key] = (
                            wrist[0],
                            wrist[1],
                            timestamp
                        )

                # Remove stale track positions
                active_keys = {
                    (person_id, wrist_index)
                    for person_id, person in current_people.items()
                    for wrist_index in range(len(person["wrists"]))
                }

                previous_positions = {
                    key: value
                    for key, value in previous_positions.items()
                    if key in active_keys
                }

        processed_frames += 1
        frame_number += 1

        progress_bar.progress(
            min(processed_frames / frames_to_process, 1.0)
        )

        if processed_frames >= MAX_PROCESSED_FRAMES:
            break

    cap.release()

    return observations


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a video for analysis",
    type=["mp4", "avi", "mov"]
)

if uploaded_file:

    st.video(uploaded_file)

    if st.button("Analyse Video", type="primary"):

        progress_bar = st.progress(0)

        status = st.empty()

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=Path(uploaded_file.name).suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                video_path = temp_file.name

            status.info("Analysing video with YOLO Pose and ByteTrack...")

            observations = analyse_video(
                video_path,
                progress_bar
            )

            os.remove(video_path)

            progress_bar.progress(1.0)

            status.success("Video analysis completed.")

            st.divider()

            # ------------------------------------------
            # RESULTS
            # ------------------------------------------

            st.subheader("Analysis Summary")

            col1, col2 = st.columns(2)

            col1.metric(
                "Potential Movement Events",
                len(observations)
            )

            unique_people = set()

            for event in observations:
                unique_people.add(event["Tracked Person"])
                unique_people.add(event["Nearby Person"])

            col2.metric(
                "People Involved in Flagged Events",
                len(unique_people)
            )

            st.divider()

            st.subheader("Movement Event Log")

            if observations:

                df = pd.DataFrame(observations)

                st.warning(
                    "The following events are movement-based flags "
                    "requiring human review. They are not confirmed incidents."
                )

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Event Log (CSV)",
                    data=csv,
                    file_name="smart_guardian_events.csv",
                    mime="text/csv"
                )

            else:

                st.success(
                    "No movement events matching the configured "
                    "heuristics were flagged in this video."
                )

                st.caption(
                    "This does not establish that no concerning behaviour "
                    "occurred. The system may miss events."
                )

        except Exception as e:

            st.error(f"An error occurred during analysis: {e}")

        finally:

            if "video_path" in locals() and os.path.exists(video_path):
                os.remove(video_path)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Smart Guardian | YOLO Pose + ByteTrack | "
    "Experimental movement analysis with human oversight"
)
