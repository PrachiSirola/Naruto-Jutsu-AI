# Hand Seal Jutsu (Naruto Jutsu AI)

Personal project: recognise Naruto-style hand seals from a laptop webcam and trigger Jutsu effects.
One Python engine does all the AI; a React UI (later) only displays results.
Full history of decisions and bugs: `docs/PROJECT_HISTORY.md`. Read it before changing design.

## Scope decisions (confirmed by the owner)
- **Web app only for now.** No Electron, PyInstaller or desktop packaging until the web app is fully built and tested.
- Recognition for the owner only (one person's hands). Linux Mint, Python 3.12, `venv` + pip.
- First dataset: seals `ox, hare, monkey, tiger, snake` plus `idle`; `cross` (Shadow Clone) added later (see `SEAL_CLASSES` in `config.py`).
- Effects: original only (particles, CSS, shaders, CC0 sound). Never bundle anime clips, music or character art.
- Pace: about 15-17 hours a week.

## Architecture
- `engine/` (Python package `jutsu_engine`): camera -> MediaPipe landmarks -> features -> classifier -> stabiliser -> sequence matcher -> Jutsu engine. `server/` holds FastAPI: `/ws/stream` (one binary message per frame: JSON + JPEG) and `/api/jutsus`. The camera runs only while a page is open. Keep it on 127.0.0.1 by default (`run_server.py --lan`, asked for by the owner, serves the Wi-Fi address over HTTPS, demands a key on the stream, and gives each page its own pipeline fed by that device's camera) and keep the Origin and Host checks: without them any website could watch the camera.
- `frontend/` (React + TypeScript + Vite). Display and control only; no recognition logic.
- Without `--lan` the Python engine opens the camera itself. With `--lan` the page sends JPEG frames (`frontend/src/browserCamera.ts` to `BrowserCamera` in `capture/camera.py`); the page picks this mode when it is served over HTTPS.
- Jutsu library is data (`data/jutsus.json`), not code. Logic is in `engine/src/jutsu_engine/jutsu.py` (no clock or camera inside).

## Feature vector (FEATURE_DIM = 184) - see `engine/src/jutsu_engine/vision/features.py`
- 2 hand slots, each 21 landmarks x 3, centred on wrist and divided by hand size (rotation kept).
- Slot order: two hands sorted by wrist x (left of screen = slot 0). **A single detected hand is always slot 0** (MediaPipe often merges touching hands into one detection; position-based slots flipped near the image centre).
- Plus presence flags, 5x5 fingertip distances between hands, wrist distance, finger bend angles.
- Camera image is mirrored (`JUTSU_MIRROR`, default on). Keep the same setting for recording and live use.
- Recordings store raw landmarks too, so features can be rebuilt (`load_dataset(..., rebuild=True)`).

## Commands (run from repo root, venv active: `source .venv/bin/activate`)
```bash
python scripts/check_env.py               # python, packages, cameras, model
python scripts/run_camera.py              # Phase 0: live camera + FPS
python scripts/run_tracker.py             # Phase 1: skeleton + feature length
python scripts/record_samples.py --note "evening, lamp on"   # Phase 2: recorder (new session per sitting)
python scripts/dataset_stats.py           # per-class counts and gaps
python scripts/train_classifier.py        # Phase 3: compare models on unseen sessions, save best
python scripts/run_recognizer.py          # Phase 3-4: live seals and Jutsu; t = guided seal test
cd engine && python -m pytest             # unit tests (65 pass)
cd frontend && npm install && npm run build   # build the page (npm test: 2 pass; npm run dev: live reload)
python scripts/run_server.py              # Phase 5: web app at http://127.0.0.1:8000
python scripts/run_server.py --lan        # same, for other devices on the Wi-Fi: open the printed link
```
Note: the repo folder is `~/Documents/Naruto Jutsu AI/Naruto Jutsu ` (spaces, trailing space). Always quote paths. Use `python -m pip`, not bare `pip`.

## Status
- Phase 0 (camera, ~30 FPS): done and verified on hardware.
- Phase 1 (MediaPipe tracking, features): done and verified (about 30 FPS with tracking, two hands tracked, vector length always 184).
- Phase 2 (recorder, dataset loader, stats): done. 13 sessions (all from 2026-12-25), 10,410 usable frames, 7 classes at 300+ frames and 5+ sessions.
- Phase 3 (classifier): v004 trained (RBF SVM, 97.5% on unseen sessions; ox 94% and snake 96% are the weakest). Its confidence barely separates right from wrong frames (99.8% of frames score 0.80+), so the 0.70 threshold filters almost nothing. v004 is not tested live. Training takes about 9 minutes.
- Phase 4 (stabiliser, sequence matcher, Jutsu engine): works live. Browser run with v004: about 38 of 42 tries (Ember Burst 8/8, Stone Rampart 21/24, Storm Fang 9/10). Known issue: ox to hare is sometimes read as tiger. Still missing: 10 minutes without seals.
- Phase 5 (FastAPI + React live view): done, tested live by the owner.
- Phase 6 (effects): WebGL2 shaders in `frontend/src/effects/`, synthesised sound, person mask (`vision/segmenter.py`), Preview buttons. Checked with a drawn test person and with the webcam running, not judged by the owner yet. Effect times in `shaders.ts` and `sound.ts` must match. No seal can fire during `effect_s`.
- `cross` class: recorder key 6; training leaves out classes with fewer than 4 sessions; a model with different seals is saved but never becomes latest by itself. Training with `--recipe svm_rbf` takes about 4 minutes; the full comparison much longer.
- v006 is latest (2026-12-26, the owner tested it live and approved it). It fixes v005 reading a free hand as `cross`: RBF SVM, 96.5% on unseen sessions, tiger slightly weaker. The old `cross` takes are in `data/samples_removed/`, out of training.
- Next: Phase 7 (hardening).

## Working style
- Before building a new phase, ask 3-5 short multiple-choice questions to settle scope.
- Deliver complete, runnable files plus tests; run the tests before saying it works.
- Find the root cause with real data before changing design (see the camera FPS bug in the history).
- Say plainly what was not tested (anything needing the webcam).
- Flag wrong assumptions and explain why.

## Known hardware facts
- Webcam `/dev/video0` supports MJPG 640x480 at 30 FPS. Do NOT set `CAP_PROP_BUFFERSIZE=1` (halved FPS to ~15 on this camera).
- `exposure_dynamic_framerate` was on by default; turning it off did not change FPS, but it can drop FPS in dim light: `v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0`.
