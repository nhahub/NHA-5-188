# AI Fall Detection Project

An end-to-end fall detection system that processes human activity video and predicts **Fall** or **Not Fall**.

## Project Pipeline

```text
RGB Frames
   ↓
Human Detection
   ↓
Pose / Temporal Feature Extraction
   ↓
ML Fall Classifier
   ↓
Backend API
   ↓
Frontend
```

The project uses the **UR Fall Detection Dataset** for development and prototyping. Raw RGB sequences are used for the vision pipeline, while the extracted UR Fall feature CSV is used as an early ML prototype dataset.

> The extracted UR Fall features are **not assumed to be the final features** used by the complete system.  
> The final classifier input will depend on the temporal features produced by the Pose & Feature Engineering stage.
## Project Documentation

The detailed timeline, responsibilities, handoff contracts, weekly tasks, and acceptance criteria are maintained in Notion:

**[Fall Detection — Full Team Timeline & Handover Guide](https://app.notion.com/p/Fall-Detection-Full-Team-Timeline-Handover-Guide-3e6c52e9fae58179b0cbc61832cdc2f9?source=copy_link)**

The Notion guide is the main reference for the current agreed workflow and team handoffs.

## Dataset

**UR Fall Detection Dataset**

The dataset contains fall and Activities of Daily Living (ADL) sequences and includes RGB/depth recordings and sensor information.

Official reference:

https://www.fenix.ur.edu.pl/~mkepski/ds/uf.html

## Team

| Area | Owner(s) | Responsibility |
|---|---|---|
| Human Detection | Malak | Detect the person in RGB frames and produce bounding boxes |
| Pose & Feature Engineering | Salma + Jana | Extract keypoints and temporal movement features |
| ML / Classifier | Ahmed + Farida | Train, evaluate, save, and document the Fall / Not Fall classifier |
| Backend | Ahmed + Andrew | Expose the trained model through an inference API |
| Frontend | Malak + Jana | Display prediction results and connect to the backend |

## Project Timeline

| Week | Main Goal |
|---|---|
| Week 1 | Dataset setup, data understanding, contracts, and first prototypes |
| Week 2 | Human detection and pose/keypoint extraction |
| Week 3 | Feature dataset, baseline classifier, and backend skeleton |
| Week 4 | Temporal model improvement and pipeline integration |
| Week 5 | Freeze features/model and stabilize backend/frontend integration |
| Week 6 | End-to-end testing, debugging, documentation, and final demo |

## Data Flow and Handoffs

### 1. Human Detection Output

The detection stage should preserve the frame identity and return information similar to:

```text
sequence_id
frame_id
frame_reference
x1
y1
x2
y2
detection_confidence
```

### 2. Pose / Feature Output

The pose team converts movement across frames into numerical temporal features.

Example structure:

```text
sequence_id
window_id
start_frame
end_frame
feature columns...
fall_target
```

Candidate features may include body angle, movement speed, vertical displacement, hip height, bounding-box ratio, and stay-down duration.

### 3. ML Model Package

The ML stage should eventually provide:

```text
saved model
preprocessing/scaler if used
ordered feature list
classification threshold
class mapping
example input
example output
model version
```

Binary target:

```text
1 = Fall
0 = Not Fall / ADL
```

### 4. Backend Response

A final backend response may contain:

```json
{
  "prediction": "Fall",
  "confidence": 0.91,
  "model_version": "v1"
}
```




## Final Goal

The final system should allow a test sequence to pass through the complete pipeline:

```text
Video / Frames
→ Human Detection
→ Pose / Temporal Features
→ Fall Classifier
→ Backend API
→ Frontend
→ Fall / Not Fall Result
```


## Run the Python workflow

Run the commands from the project root with Python 3.10 or later.

### Open the dashboard

```powershell
python -m pip install -r requirements.txt -r requirements-vision.txt
python -m uvicorn backend.main:app --port 8001
```

Open [the local dashboard](http://127.0.0.1:8001/app/). Create an account or sign in. Choose **Individual / guardian** for your household or **Nursing home** for a facility. Signup creates your first location automatically. Add elders under **People & locations**; the **My elders / Residents** dashboard opens each elder's history. Both account types support multiple elder profiles; nursing homes also support multiple care locations.

Accounts use salted scrypt password hashes and revocable, one-day HttpOnly session cookies. API routes enforce location ownership, including care contacts, face references, history and live camera access. Sign out invalidates the session. Authentication attempts are limited per client IP in the single server process.

Existing records are retained but are not assigned to new signups automatically. After creating the intended account, a trusted administrator on the server can explicitly migrate a legacy location and all its profiles and history:

```powershell
python -m backend.claim_location --email guardian@example.com --location 1
```

The command refuses already-owned locations and mismatched account/location types. Back up `fall_detection.db` before migrating. A nursing-home account currently represents one shared workspace login; separate staff invitations and staff permission levels are not implemented.

FastAPI serves the frontend and API on the same port. Train Stage 4 using the command below if the dashboard reports that its model is unavailable. Set `FALL_POSE_WEIGHTS` before starting the server to use an existing local pose checkpoint. Otherwise the first analysis may download the configured YOLO weights.

- **Live camera** is available inside each elder profile beside **Upload video** and **Fall history**. Open a profile, choose **Live camera**, and press **Start live monitoring**. Frames stream to `/profiles/{person_id}/live`; the server checks profile access and derives its location. Keep only that resident in view: this is a profile-assigned camera, not automatic identity recognition. Each connection keeps its own YOLO Nano Pose tracker and fall-episode state. Detected falls are saved to that profile?s history and queue alerts, including opted-in family follow-ups. Frames are not saved. The camera stops when you change tabs or profiles, hide the browser tab, sign out or press Stop. Slow processing is displayed because frame gaps can prevent fall detection.
- **Monitor** accepts video uploads and short browser webcam recordings. Stop the recording, then select **Analyze video**. Use **Save recording** if you want to retain a webcam clip for troubleshooting. Review the marked track and choose its profile before saving a detected event to history. Uploads are removed from the server after analysis.
- **Combined detection** can also mark rapid drops as **Possible fall · Review**, including some overhead views where the head or top of the tracked box drops as the visible body shortens. These candidates require manual confirmation before they appear in history or alert delivery. The separately trained fallen-posture score can corroborate a recent descent on the same tracked person.
- **People & locations** creates records used to assign events and offers an optional face preview for a photo and reference ZIP. Enable the OpenCV contrib environment below and start the server from that environment. The preview does not assign profile identities to fall events.
- **Event history** shows saved events and webhook delivery by person or location. It also accepts manual events.
- **Feature prediction** accepts an 83-feature JSON object such as `artifacts/stage4/example_input.json`.

Webcam recording requires browser camera permission on localhost or HTTPS. Each profile offers Upload video for completed clips and Live camera for continuous browser monitoring. The Python webcam command below also supports continuous local monitoring. Live browser monitoring permits one camera per account and two total per server process. Run one Uvicorn worker for this pilot. Use `FALL_LIVE_POSE_WEIGHTS` to select a local Nano Pose checkpoint; otherwise the first live connection may download `yolo11n-pose.pt`. Run the separate alert worker for webhook delivery.

### Pilot a CCTV camera

Create the care location and its residents in **People & locations**. In **Care records**, add on-duty nurse contacts for that location and family contacts for each resident. Enable webhook notifications for the intended recipients. With permission, enroll 3–10 reference photos per resident in the optional OpenCV contrib environment.

Run the monitor and alert worker on the machine where FastAPI and SQLite run. Set `FALL_CAMERA_URL` to the camera's RTSP URL in the monitor terminal. Keep that URL private. Replace the location ID and camera name below with your own.

```powershell
python -m fall_detection.cctv --location 1 --camera "Common room"
python -m backend.alerts
```

Use a separate terminal for the alert worker and configure its webhook first. The camera monitor defaults to Nano Pose with the fast pose rule. Add `--stage4` to also check the trained classifier, `--device 0` for a supported CUDA GPU, and `--identify` to suggest a resident from enrolled faces. Restart the monitor after changing face references. To exercise the same alert path from a file, run the monitor with `--replay recording.mp4` against a test location. The `--imgsz` override is for benchmarking. In the local test, 416 px processed faster and missed a fall detected at the default size.

The monitor processes the latest available frame and retries interrupted streams. Dropped frames can still hide a fall. An event enters the nurse queue even if the person's face is obscured. A face match is a suggestion. Confirm the resident in **Care records** to include the fall in their history and totals. Confirmation queues a separate follow-up for opted-in family contacts. The camera alert goes to opted-in nurse contacts for the location. Desktop alerts can also be enabled in the care browser page while it stays open.

This build is a local pilot. Before a care-home rollout, measure missed falls, false alarms, and time from fall to nurse receipt on the actual cameras, devices, and notification channel. Keep staff response procedures in place. Before network deployment, configure HTTPS and `FALL_COOKIE_SECURE=1`, shared authentication rate limits, account recovery, staff-specific access if needed, and a retention policy for resident and face records. Keep this pilot local until that deployment work is complete.

### Project folders

- `frontend/` contains the dashboard HTML, styles, and browser code.
- `backend/` contains FastAPI routes, SQLite records, and the alert worker.
- `fall_detection/` contains pose extraction, episode tracking, and model training and inference.
- `data/stage3/` holds the team handoff and `data/week1/` holds the original frame-level dataset.
- `notebooks/` contains the original research notebooks. `tests/` contains regression tests. Generated models and test output go under ignored `artifacts/`.

### Training dependencies

```powershell
python -m pip install -r requirements.txt
```

### Run fall monitoring on a video or webcam

```powershell
python -m pip install -r requirements-vision.txt
python -m fall_detection.video recording.mp4 --output artifacts/annotated.mp4 --events artifacts/events.json
```

Use `0` in place of `recording.mp4` for the default webcam. The camera preview opens automatically. Press Q to stop. The first run may download `yolo11n-pose.pt`, or you can use `--weights` to supply a local copy.

To use the trained Stage 4 model from `artifacts/stage4/`, add `--stage4`.

```powershell
python -m fall_detection.video recording.mp4 --stage4 --output artifacts/annotated.mp4 --events artifacts/events.json
```

Stage 4 defaults to `yolo11l-pose.pt` at image size 640 and detection confidence 0.10. Pass `--weights` to use a local pose checkpoint. The video command tracks each person with ByteTrack, computes the Stage 3 feature vector on each complete 30-frame window with a 15-frame stride, and applies the trained classifier and saved threshold. It skips windows with frame gaps or insufficient pose data and carries horizontal-posture duration across overlapping windows. The JSON report includes the number of windows scored, and each fired event includes its model score and version. Windows at the end of a track that are shorter than 30 frames are excluded from live scoring. The offline exporter retains its original partial-tail policy.

Both modes share event persistence and the optional profile-to-history flow described below. Stage 4 uses a positive classification to trigger the event. The rule-based mode uses the posture transition to trigger it.

1. `video.py` reads frames with OpenCV. YOLO11 Pose extracts keypoints and ByteTrack assigns a track ID to each person.
2. `episodes.py` measures torso angle, hip height, and box shape for each track. It compares a horizontal pose against upright poses from the previous 1.2 seconds and looks for a hip drop or a reduction in visible body height. The horizontal pose must persist for 0.4 seconds before the monitor emits an event.
3. Each track keeps its own fallen state and produces one event until sustained upright recovery. Tracks expire after prolonged loss. The command writes the event report and optionally annotates the video.
4. For mapped tracks, `video.py` posts the confirmed event to `POST /history/events`. `backend/main.py` validates the profile, looks up its location, and stores the event in SQLite.

To save video events in the app, start the API with `python -m uvicorn backend.main:app --port 8001` and sign in through the dashboard and create a location and profile. `/docs` uses the same browser session. Command-line HTTP history delivery requires `FALL_API_TOKEN` containing a valid session token; it expires after one day. Obtain it from the `rafiq_session` cookie of a local `/auth/signin` response using a private client; never commit or share it. History works without a Stage 4 model package. Pass the verified mapping between the track ID shown in the video and the profile ID, for example `--profile 1=42 --api-url http://127.0.0.1:8001`. Mappings apply to the current run and can be repeated for multiple people. Unmapped events stay in the report. Recorded clips provide a video-relative event time in the report and history notes. The API timestamps those history records at ingestion. Webcam events include their detection time. View saved events at `GET /history/person/{person_id}`.

Evaluate each detector on representative fall and daily activity recordings before relying on its event decisions. The Stage 4 smoke test used the smaller YOLO11 Nano pose checkpoint as an explicit override. Raw-video scores depend on the pose checkpoint, tracking, and frame timing. The original handoff was generated from saved URFD keypoints.

### Deliver fall alerts

Fall events enter the database with `alert_status: pending`. Run the alert worker in a separate terminal from the API. Set the webhook URL to a receiver you control.

```powershell
$env:FALL_ALERT_WEBHOOK_URL = "http://127.0.0.1:9000/alerts"
python -m backend.alerts
```

For an authenticated receiver, set `FALL_ALERT_WEBHOOK_TOKEN` with its bearer token. The worker polls every second, sends the event and any opted-in recipient numbers to the configured receiver, and marks the record `sent` after a 2xx response. Failed delivery stays pending for retry. The receiver should deduplicate requests using the `Idempotency-Key` header, which remains stable across retries. Use `--once` to attempt the current queue and exit. Run a single worker for each database. The webhook acknowledgment confirms receipt by the receiver. Any email, SMS, or push notification depends on what the receiver does.

### File responsibilities

- `fall_detection/prepare_data.py` recreates the Week 1 frame-level CSV and saves its plots. The existing CSV is in `data/week1/`.
- `fall_detection/vision.py` previews person and face boxes independently of fall monitoring. Run `python -m fall_detection.vision recording.mp4 --output artifacts/people.mp4`.
- `fall_detection/video.py` is the video and webcam fall-monitoring entry point. It handles pose inference, tracking, video annotation, and history delivery.
- `fall_detection/episodes.py` converts keypoints to posture measurements and manages fall and recovery state for each track.
- `fall_detection/stage3.py` is the Python port of the notebook's feature, label, and export logic. To rebuild the Stage 3 tables from a timestamped keypoint CSV, run `python -m fall_detection.stage3 --keypoints pose_keypoints_all.csv --output artifacts/stage3`. Supply `--fps` if the input has no timestamps.
- `fall_detection/live_features.py` adapts tracked keypoints to the Stage 3 schema and computes rolling Stage 4 inputs with bounded per-track buffers.
- `fall_detection/train.py` trains the temporal classifier and exports its fitted pipeline, threshold, metrics, and example request data.
- `fall_detection/classifier.py` validates the exported model package, orders incoming features, and applies the saved threshold.
- `backend/main.py` serves health, feature-window predictions, locations, profiles, and event history. `backend/schemas.py` defines request and response validation. `backend/models.py` defines stored records, and `backend/database.py` opens the SQLite database.
- `backend/alerts.py` delivers queued falls to the configured webhook and records acknowledged deliveries.
- `tests/test_episodes.py` checks fall confirmation, recovery, missing poses, track isolation, and confidence filtering. Run it with `python -m unittest discover -s tests`.
- `notebooks/` keeps the original notebooks for reference.

To recreate the Week 1 dataset from its remote source, run `python -m fall_detection.prepare_data --output artifacts/week1/urfall_cleaned.csv`.

### Optional face identification

The default vision install uses the OpenCV wheel selected by Ultralytics. The optional `--faces faces.zip` argument needs the contrib wheel for LBPH. In a separate environment with the vision dependencies installed, uninstall `opencv-python` and install `opencv-contrib-python`. Both provide `cv2`, so keep just one wheel in that environment. Ultralytics declares the main wheel by package name, so a dependency reinstall can restore it. Store photos under `person-name/photo.jpg` in the archive.

### Train and serve predictions

The Stage 3 handoff in `data/stage3/` includes `pose_windows_labeled_final.csv`, `feature_definitions 2.csv`, and `feature_columns 2.json`. The classifier expects 83 ordered predictors. The Week 1 CSV contains a different set of frame-level measurements. The original extractor notebook, `stage3_pose_feature_engineering_30_15_15_refined.ipynb`, is kept in `notebooks/` as a reference.

```powershell
python -m fall_detection.train --windows data/stage3/pose_windows_labeled_final.csv --definitions "data/stage3/feature_definitions 2.csv" --feature-list "data/stage3/feature_columns 2.json"
python -m uvicorn backend.main:app --port 8001
```

Training writes to `artifacts/stage4/` by default. For a different output folder, pass `--output` when training and set `FALL_MODEL_DIR` before starting the API. Load only model artifacts you trust. Use the same scikit-learn version for training and serving.

Open [the interactive API docs](http://127.0.0.1:8001/docs) or submit the exported example from PowerShell.

```powershell
$features = Get-Content artifacts/stage4/example_input.json -Raw
$body = '{"features":' + $features + '}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/predict -ContentType application/json -Body $body
```

Each prediction scores one pose window. Send all feature keys and use JSON `null` for missing measurements. The API orders inputs using the model configuration, applies the fitted preprocessing, and compares the fall score against the saved threshold. `GET /health` reports whether the classifier loaded. The prediction endpoint returns HTTP 503 until a model package is available and the API is restarted.

When annotated end-of-window states are available, training also saves `fallen_posture.joblib`. It learns whether the window ended in an annotated fallen posture. Its threshold is selected on validation recordings, separately from the falling-transition threshold. The held-out metrics are recorded under `fallen_posture` in `model_config.json`. The extra score supports footage review and does not change the automatic nurse alert threshold.


### Backend execution and verification

`uvicorn` starts `backend.main:app`. Startup creates missing SQLite tables in `fall_detection.db` and attempts to load the Stage 4 package. Missing Stage 4 artifacts do not prevent sign-in, care records, or live pose-rule monitoring. HTTP requests validate the account session before reading or writing its locations. Live webcam frames are processed in a worker thread, one outstanding frame per browser connection; detected episodes become `CameraFall` rows. The separate `python -m backend.alerts` process delivers queued webhooks. Profile live-camera events are assigned to the selected resident and queue opted-in family follow-ups. Unidentified camera events from other sources still require resident confirmation.

Run `python -m unittest discover -s tests` (install `httpx` for FastAPI client tests if missing). The account tests cover sign-in/out, expiration, duplicate signup, cross-origin rejection, multiple residents, cross-account isolation and mocked live event persistence. Actual camera accuracy and processing speed need testing with representative footage and hardware. This build does not include email verification or password recovery.


### Model loading and video frame-count warnings

The API honors `FALL_MODEL_DIR` first. Otherwise it uses `artifacts/stage4` when that directory exists, or the existing trained package in `analysis/model_results` when it does not. Restart the API after changing configuration. An explicitly configured or existing but incomplete package is reported as unavailable instead of silently switching models. Model weights, thresholds and pose settings are unchanged.

Recorded-video analysis tolerates an end-of-file shortfall only when it is at most three frames AND at most 1% of the reported total. For example, 498 decoded frames out of 500 now returns results with a visible warning. Larger shortfalls and videos with no decoded frames still fail. Warnings describe missing frames, not a verified absence of falls.
