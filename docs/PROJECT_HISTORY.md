# Project history: what happened in each phase

Goal: sit in front of the laptop, perform Naruto hand seals, have the AI recognise them and fire Jutsu
effects. Treated as a real computer-vision project, not a basic gesture demo.

## Planning (before any code)
A 14-section roadmap was written (feasibility, stack, architecture, landmarks, dataset, recognition,
algorithms, Jutsu engine, folders, integration, deployment, testing, phases, risks). Key decisions:
- One Python engine owns the camera and all AI; React is only the display. FastAPI WebSocket + REST.
- Do not train a hand detector. Use MediaPipe's 21 landmarks per hand and train a small classifier on them.
- Start with scikit-learn (no TensorFlow/PyTorch) because input is only ~184 numbers per frame.
- Naruto media is copyrighted: build original effects, use licensed or CC0 assets.
- Owner's choices: only me, 3-5 seals for 2-3 Jutsu, original effects only, Linux Mint, 15-17 h/week.
- Later change: **desktop (Electron/PyInstaller) postponed** until the web app is fully tested.

Phases after that change (8 total):
| Phase | Goal | Status |
| --- | --- | --- |
| 0 | Setup, webcam window, FPS | Done |
| 1 | MediaPipe tracking, features | Done |
| 2 | Recorder and dataset tools | Done |
| 3 | Train classifier, single-seal recognition | Done (v003); retest on another day |
| 4 | Stabiliser, sequence matcher, Jutsu logic | Works live; Stone Rampart fix and 10-minute idle test pending |
| 5 | FastAPI + React UI | Done |
| 6 | Effects and Jutsu library editor | Effects built; `cross` samples and editor pending |
| 7 | Hardening, tests, performance | Planned |

## Phase 0: setup and camera
Built: project skeleton, `config.py`, threaded `Camera` (always returns the newest frame),
`run_camera.py`, `check_env.py`, `download_model.py`, `setup.sh`.

Problems and fixes (found with real measurements):
1. `pip` missing on Linux Mint: installed `python3-venv python3-pip`.
2. Folder path has spaces: scripts quote paths; use `python -m pip`. An edit left a stray `pip` in
   `setup.sh` ("unknown command python"); fixed the line to `python -m pip install -e "./engine[dev]"`.
3. **FPS stuck at ~15.** Checked with `v4l2-ctl`: camera supports 30 FPS MJPG 640x480.
   - `exposure_dynamic_framerate` was on; turning it off did NOT change FPS.
   - Raw OpenCV read gave 30 FPS, but the `Camera` class gave 15: root cause was my line
     `cap.set(CAP_PROP_BUFFERSIZE, 1)`. V4L2 needs at least two buffers; with one, frames were dropped.
   - Removing the line gave 30.1 FPS. The threaded reader already discards old frames.

## Phase 1: hand tracking and features
Built: `HandTracker` (MediaPipe Tasks API, VIDEO mode, model file `data/models/hand_landmarker.task`),
skeleton drawing, `features.py` (184-number vector), 14 unit tests, `run_tracker.py`.

Design of the vector: wrist-centred, size-scaled landmarks per hand slot; presence flags; fingertip
distances between hands; wrist distance; finger bend angles. Landmark coordinates are converted to pixels
before normalising so the image aspect ratio does not distort them.

Verified on the owner's screen recording: ~30 FPS with tracking, both hands tracked when apart, vector
length 184 with 0, 1 or 2 hands.

Finding from the recording: with palms pressed together or fingers interlocked, MediaPipe often reports
ONE hand. The first version assigned a single hand to slot 0 or 1 by which half of the image it was in,
so a merged pair near the centre could flip slots between frames. Fix: a single hand is always slot 0.
This also means the classifier must be trained on what the tracker really outputs for these seals,
including merged and partly hidden hands.

## Phase 2: recorder and dataset
Built:
- `TakeRecorder` (no camera code; testable with a fake clock): 3 s countdown, 5 s recording, one `.npz`
  per take in `data/samples/<session>/<seal>_<timestamp>_<n>.npz` (features, raw landmarks, hands per
  frame, metadata, note). Undo deletes the last take of the session.
- `dataset.py`: `load_dataset` (optionally rebuild features from raw landmarks), `count_samples`,
  `clean` (drop no-hand frames except idle), `split_by_session` (never split frames randomly:
  neighbouring frames are near-identical and would inflate accuracy).
- `record_samples.py` (OpenCV window, keys 1-5 seals, 0 idle, SPACE take, u undo, c cancel, q quit) and
  `dataset_stats.py` (counts, hand-count breakdown, warnings for low frames or few sessions).
- 25 unit tests pass. The recorder window itself needs the webcam and was not run by the assistant.

Owner's choices: classes ox, hare, monkey, tiger, snake + idle; OpenCV keyboard recorder; 3 s + 5 s takes.

Recording advice: new session per sitting (vary time of day, distance, light), 300+ usable frames per
class, 5+ sessions, hold the seal and move slightly, include merged/hidden-hand poses, and record plenty
of idle (hands down, moving, in-between poses).

## Phase 3: classifier (v003, 2026-12-25)
Built: `training/train.py`, `scripts/train_classifier.py`, 8 tests. Compares Random Forest, RBF SVM and MLP,
each with and without augmentation (rotation and noise; shift and scale are already removed by the features).
Validation leaves one session out. The nested score also picks the model without seeing the test session.

Data: 6 sessions, all recorded on one day between 16:01 and 16:25; 3,823 usable frames.

Finding: `20261225-162301/tiger_20261225-162418-990_003.npz` looks like snake recorded under the tiger label.
Models trained on the other sessions read it as snake, and that session has no snake take. It was
excluded from v001. The owner then confirmed the mistake, so the file was relabelled and renamed to
`snake_20261225-162418-990_003.npz` (only the label changed) and v002 was trained on all takes.
Tiger now has 4 sessions.

| Nested recall | hare | idle | monkey | ox | snake | tiger | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wrong label included (300 trees) | 99.5% | 96.8% | 98.0% | 80.2% | 65.1% | 81.8% | 87.4% |
| without that take (v001) | 99.7% | 95.5% | 98.2% | 81.0% | 78.7% | 97.6% | 92.1% |
| relabelled as snake (v002) | 99.7% | 95.6% | 98.2% | 81.6% | 83.6% | 97.9% | 92.7% |
| plus session `20261225-164247` (v003) | 99.8% | 96.6% | 99.3% | 90.7% | 89.3% | 97.1% | 95.4% |

v002 scored 98.2% on session `20261225-164247` before it was used for training. Its note says "new day", but
it was recorded at 16:43 on the same date as the others, so no other day has been tested yet.

Live check: `scripts/run_recognizer.py` (key t asks for each seal in random order and reports accuracy).
First round, 2026-12-25: 590 of 590 frames correct, 24.0 FPS average. Every class had 99-100% of frames at
confidence 0.80 or higher except snake (72.7%). One round only, held poses only, no transitions between seals.

Random Forest was cut from 300 to 100 trees: same score, much faster.

## Phase 4: Jutsu logic (2026-12-25)
Owner's choices: 3 Jutsu, sequences invented by the assistant, 3 s between seals, always listening.
Built: `jutsu.py` (`Stabilizer`, `JutsuEngine`, `load_jutsus`), `data/jutsus.json`, tests, and display in
`run_recognizer.py`, which prints every confirmed seal (with confidence), Jutsu, cooldown and reset.

Rules: a seal is confirmed when it wins 60% of frames over 0.4 s at confidence 0.70 or higher. The 3 s gap
starts when the previous seal is released. A longer Jutsu wins over a shorter one it starts with. Each Jutsu
has a 4 s cooldown, and nothing fires during the 2 s effect.

Tuning used recorded takes, each replayed with a model that never saw its session:
- Confidence 0.70 instead of the planned 0.80: same errors, but the slowest 10% of confirmations took
  0.44 s or more instead of 0.78 s. This mainly helps seals with low confidence.
- All 38 seal takes confirmed, 1 wrong extra seal, 0 false seals in 8 idle takes (about 40 s).
- Sequences joined from recordings: 110 of 117 fired the right Jutsu, 0 fired a wrong one. The joins have no
  real hand movement between seals, so live results may differ.
- A held seal was sometimes confirmed twice when tracking flickered, so a repeat of the last seal is now
  ignored unless a recipe asks for it.

First live run, 2026-12-25 (84 s, 25.0 FPS): each Jutsu fired once, none fired wrongly. While starting Stone
Rampart, snake was confirmed (93%) between two ox confirmations and reset the sequence; it is not known
whether this was an ox misread or a deliberate reset test. The 3 s timeout did not occur in this run.

Second live run (116 s, 23.8 FPS): 12 Jutsu fired, 4 each, none wrongly. The log also shows 4 sequences that look
like failed tries: the first seal is missing in three (tiger 32.9 s, snake 83.5 s, snake 96.0 s) and hare is
missing in one (49.1 s). All 4 resets came from a different seal, none from the timeout.
Bug found: a seal confirmed during the 2 s effect was thrown away, even if still held afterwards, so quickly
starting the next Jutsu lost its first seal. It now counts when the effect ends if it is still held. This fits the
32.9 s and 96.0 s misses, but the log cannot prove it because dropped seals were not printed.

Third live run (151 s, 23.2 FPS): 19 Jutsu. Cooldown worked (38.0 s) and the effect-lock fix worked (8 seals counted
exactly as the effect ended). Tries are inferred from the log: about 18 of 22 correct. Failures came from misreads
involving snake, ox and monkey at 89-98% confidence, so a higher threshold would not help. One of them (46.0 s)
turned an Ember Burst into Storm Fang.

Wrong-seal tolerance (`forgive_s`): after at least two correct seals, one wrong seal is forgiven if the expected seal is
confirmed within 0.6 s. Compared on the three live logs, 117 joined sequences, 40 s of idle and 630 random chains of
15 seals (recordings, models that never saw the session). "Extra seal" means a recipe with one real wrong seal inside:

| tolerance | 46.0 s | 94.8 s | false, 1-2 s pace | extra seal, 1-2 s pace | false, 0.6-1.6 s pace | extra seal, 0.6-1.6 s pace |
| --- | --- | --- | --- | --- | --- | --- |
| off | Storm Fang (wrong) | missed | 5 | 7 | 4 | 11 |
| 0.6 s (chosen) | Ember Burst | missed | 5 | 7 | 5 | 15 |
| 1.0 s | Ember Burst | rescued | 5 | 12 | 5 | 34 |

Joined sequences stayed at 110 of 117 and idle at 0 for every setting. Forgiving after only one correct seal was
rejected: at 1.0 s it raised false activations from 4 to 10.

v004 (2026-12-25): added session `20261225-172839` (23 takes, 2,721 frames, including between-seal idle). RBF SVM won.
Nested: hare 99.8%, idle 98.0%, monkey 99.8%, ox 93.9%, snake 96.4%, tiger 97.7%, accuracy 97.5%. On the new session,
before training on it, v003 scored 97.4%.

Confidence problem: scikit-learn's `SVC` gives vote-based one-vs-rest scores, so the calibrated confidence is high for
nearly every frame (median 0.94 on wrong frames, 0.96 on right ones). Compared on unseen sessions at threshold 0.70:

| model | accuracy | wrong frames passing | sequences right | Jutsu in chains without a recipe | fit time |
| --- | --- | --- | --- | --- | --- |
| RBF SVM (v004) | 97.5% | 185 | 84 of 84 | 2 | 8 s |
| MLP + augmentation (v003 type) | 96.5% | 123 | 83 of 84 | 6 | 19 s |
| one-vs-rest SVM | 97.7% | 115 | 84 of 84 | 2 | 66 s |
| SVM + logistic layer on pairwise margins | 97.2% | 131 | 83 of 84 | 3 | 14 s |

The Jutsu-level differences are too small to justify a change, so v004 was kept. If live tests show wrong seals during
hand movement, try the last row first: its confidence is meaningful, so the threshold works again.

Fourth live run (v004, first 200 s): Ember Burst 10/10, Storm Fang 15/15, Stone Rampart 8/13, counting Jutsu blocked by
the cooldown as recognised. Timeout resets worked 6 times. All five Stone Rampart failures were ox, a false snake,
then hare 0.2-0.6 s later. The owner approved two changes: forgive a wrong seal after one correct seal, and a 3 s cooldown.
Cost in 480 simulated chains of random seals: unwanted Jutsu 3 to 5 at 1-2 s per seal, 10 to 15 at 0.6-1.6 s.

## Phase 5: web app (2026-12-25)
Owner's choices: live view only, JPEG and results together over one WebSocket, dark scroll-inspired style.
Built: `engine/src/jutsu_engine/server/`, `scripts/run_server.py`, `frontend/`.
- The skeleton is drawn on the frame by the engine, so it always matches the picture.
- A slow page skips frames but never events. Several pages share one camera.
- The camera starts with the first page and stops with the last. Errors are shown on the page, which retries every 2 s.
- Any website can open a WebSocket to this computer, so foreign Origin and Host headers are refused.
- Left out: history, recording, settings and health endpoints, and types generated from OpenAPI (two small types only).

Browser run (v004, 272 s): 38 Jutsu from about 42 tries (inferred): Ember Burst 8/8, Stone Rampart 21/24, Storm Fang 9/10.
Remaining recognition issues:
- Moving from ox to hare is sometimes read as tiger (101.2, 111.8, 127.5 s). Wrong-seal tolerance does not help: tiger, hare
  is also the start of Ember Burst, and on equal progress the newer sequence wins. More ox-to-hare idle takes may help.
- One Storm Fang lost its first seal (218.9 s). Snake is still sometimes read just before ox (66.6 s, recovered).
- No 10-minute run without seals yet, so the false activation rate is unknown.

## Phase 6: effects (2026-12-25)
Owner's request: cinematic effects on the live picture, sound, and Shadow Clone with its own seal class (`cross`).
- One full-screen WebGL2 shader per effect plus stateless GPU particles; no video files, no 3D library, no sampled sound.
- Stone Rampart and Shadow Clone use MediaPipe's selfie segmenter (10 ms), run only during those effects. Hand tracking
  pauses for them until the last second, to keep the picture smooth.
- Effects last 4 to 6 s and no seal can fire meanwhile (before: 2 s). Change `effect_s` in `data/jutsus.json`.
- Shadow Clone is a single seal, so it has no sequence to protect it from false activations. Check this live.
- Display rate with a test picture on the Intel GPU: 52 to 60 FPS.

v005 (2026-12-25): added `cross` from 5 sessions (17 cross and 5 idle takes, 2,610 frames, recorded within about 6 minutes).
Same recipe as v004, each session unseen: accuracy on the 8 older sessions 97.6% without `cross`, 97.5% with it; per seal
the largest drop is tiger, 97.7% to 97.3%. Cross recall 98.9%. Full Jutsu logic: Shadow Clone fired in 17 of 17 cross takes and
in 0 of 56 other seal takes, 18 idle takes, 99 joined sequences and 280 random chains. Real movement between seals is not
covered by this. Added `--recipe` to the training script: it skips the model comparison but still tests every session.

## Wi-Fi mode (2026-12-26)
The owner wanted to open the app on a second laptop and use that laptop's camera. `run_server.py --lan` does this.
- Browsers give the camera only to HTTPS pages, so the server makes a self-signed certificate with openssl.
- Each page has its own pipeline (tracker, classifier, Jutsu state). At most 3 frames wait for an answer, to limit delay.
- Measured on one computer with a test picture: 30 FPS, 34 ms round trip. Not measured over real Wi-Fi.
- The model has only seen the first laptop's camera, so accuracy on other cameras is unknown.

## Shadow Clone samples withdrawn (2026-12-26)
Live, v005 reads a free hand as `cross`. The recorded idle hands do not reproduce it (0 of 250 single-hand idle frames at
confidence 0.70+), so the free-hand poses are missing from the idle class: only 250 of 2,122 idle frames show one hand, while
331 of 2,011 `cross` frames do, because the tracker merged the hands. This cause is likely, not proven.
All 17 `cross` takes were moved to `data/samples_removed/` (not used for training); the 5 idle takes of those sessions stay.
New recordings need `cross` in 4+ sessions and, just as important, idle takes with one free hand.

## v006: free hand no longer reads as cross (2026-12-26)
New recordings: 5 sessions, 12 `cross` takes and 11 idle takes, most of them one free hand. RBF SVM, 11,150 frames, 16 sessions,
accuracy 96.5% on unseen sessions, `cross` 98.1%, tiger 93.4%. The new takes, replayed through the full Jutsu logic (for v006,
with a model that had not seen the tested session):

| model | Shadow Clone fired in cross takes | fired in idle takes | idle frames read as cross |
| --- | --- | --- | --- |
| v005 | 12 of 12 | 6 of 11 | 429 of 1,284 |
| v006 recipe | 12 of 12 | 1 of 11 | 68 of 1,284 |

Cost: more tiger frames read as idle. With the same six test sessions, tiger frames right fell from 97.0% to 92.8%, but all
10 tiger takes were still confirmed; the other seals did not change. v006 did not become latest by itself because its score is
lower than v005's, but that score includes the new, harder idle takes, which v005 was never scored on.
The owner tested v006 live, was satisfied, and made it latest (2026-12-26).

## Plan for the next phases (from the roadmap)
Phase 3 - train: Pipeline(StandardScaler + classifier); compare Random Forest, SVM (RBF), MLP on the same
session-based split; report accuracy, per-class recall, confusion matrix; save versioned `.joblib` with
class list and metrics; do not promote a model worse than the saved one. Augment landmarks (rotation
about +/-15 degrees, scale +/-10%, shift, noise) using the stored raw landmarks. Target: 85%+ recall per
seal on unseen sessions (90%+ later).

Phase 4 - recognition logic:
- Stabiliser: vote over last 8-10 frames, confidence >= 0.80, hold 0.3-0.5 s, idle never confirmed.
- Sequence matcher: next seal within 2-3 s or buffer clears; seal must be released before the same seal
  counts again; longest match wins when one recipe is a prefix of another.
- Guards: per-Jutsu cooldown 3-5 s, global lock while an effect plays, optional armed mode.
- These numbers are starting guesses to tune with real data. Log every decision with its confidence.
- Jutsu recipes live in `jutsus.json` (id, name, sequence, gaps, cooldown, min_confidence, effects).

Phase 5 - FastAPI + React: WebSocket `/ws/stream` (frame, hands, prediction, buffer, events), REST for
Jutsu library, recording, training, history, settings, health. Bind to 127.0.0.1. Generate TypeScript
types from the OpenAPI schema.

Phase 6 - effects: sound, CSS/Canvas particles, video overlays (own or CC0), hand-anchored effects using
palm position, Jutsu library editor. Note: Shadow Clone uses a cross-shaped seal (extra class `cross`)
and Rasengan has no seals (custom gesture). Verify any sequence against a fan wiki or invent your own.

Phase 7 - hardening: scenario tests (low light, backlight, clothing, second person, hidden hands),
replay tests from recorded landmark streams, profiling with py-spy. Targets: fewer than 1 false
activation per 10 minutes idle, camera-to-prediction latency under 100 ms, 25+ FPS.

Later (not now): desktop wrapper, hosted web version (would need browser-side camera capture),
per-user calibration, motion-based gestures.
