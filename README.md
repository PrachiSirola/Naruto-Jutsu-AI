# Hand Seal Jutsu: Phase 0-1

Camera loop, MediaPipe hand tracking and the feature pipeline (web app only for now).

## Setup (Linux Mint, Python 3.12)

```bash
sudo apt install python3-venv python3-pip      # once, if missing
cd hand-seal-jutsu
bash scripts/setup.sh                           # venv, dependencies, hand model download
source .venv/bin/activate
python scripts/check_env.py
```

If the camera will not open: `sudo usermod -aG video $USER`, then log out and in.
If the model download fails, save the file from the URL printed by the script to
`data/models/hand_landmarker.task`.

## Run

```bash
python scripts/run_camera.py --list     # which /dev/video indices exist
python scripts/run_camera.py            # Phase 0: live camera + FPS
python scripts/run_tracker.py           # Phase 1: skeleton + FPS + feature vector length
python scripts/run_tracker.py --camera 2 --print-every 30
cd engine && python -m pytest           # unit tests
```

Environment overrides: `JUTSU_CAMERA_INDEX`, `JUTSU_FRAME_WIDTH`, `JUTSU_FRAME_HEIGHT`, `JUTSU_MIRROR=0`.

## Phase 0-1 acceptance checks

- `run_camera.py`: runs 5 minutes without freezing, 25+ FPS at 640x480.
- `run_tracker.py`: skeleton follows both hands; overlay shows `Feature vector length 184`.
- Show one hand, then two, then none: no crash, vector length stays 184.
- `pytest`: all tests pass.

## Feature vector (184 numbers per frame)

See the docstring at the top of `engine/src/jutsu_engine/vision/features.py`.
Keep `JUTSU_MIRROR` the same when recording training data and when running live.

## Phase 2: record the dataset

Classes: ox, hare, monkey, tiger, snake + idle (edit `SEAL_CLASSES` in `engine/src/jutsu_engine/config.py`).

```bash
python scripts/record_samples.py --note "evening, lamp on, 60 cm"   # one NEW session per sitting
python scripts/dataset_stats.py                                      # counts and gaps
```

Recorder keys (click the video window first): `1-5` choose a seal, `0` idle, `SPACE` take
(3 s countdown, 5 s recording), `u` undo last take, `c` cancel, `q` quit.

How to record well:
- One sitting = one session. Aim for 5+ sessions: different time of day, distance, light, sleeves.
- During a take, hold the seal and move slightly (tilt, shift closer or further).
- Include partly hidden and merged-hand poses: that is what the tracker really outputs for these seals.
- Idle: hands down, hands moving, in-between poses, random gestures. As many frames as the seals.
- If the screen warns "frames had NO hands", press `u` and retake.

Each take is saved to `data/samples/<session>/<seal>_<timestamp>.npz` with features, raw landmarks
(so features can be rebuilt later) and notes. Targets: 300+ usable frames per class, 5+ sessions.

## Phase 5: web app

```bash
(cd frontend && npm install && npm run build)   # once, and after changing the page (Node 20.19+)
python scripts/run_server.py                    # then open http://127.0.0.1:8000
```

The camera is on only while the page is open. The page works on this computer only,
unless you add `--lan`: then open the printed `https://` link on another device on the same Wi-Fi. In that mode every device
uses its own camera and this computer does the recognition; the camera of this computer is not opened. The certificate is
self-made (`data/tls/`), so the browser shows a warning once: choose Advanced, then proceed, and allow the camera. The link
holds a key that changes at every start. Close `run_recognizer.py`
and the recorder first: only one program can use the camera.
