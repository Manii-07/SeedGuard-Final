# SeedGuard Final

SeatGuard is a Windows desktop computer vision project that controls access to a demo workspace using a live webcam. The enrolled owner can return to the calibrated seat and unlock automatically. The app keeps checking the seat after unlock. Inference runs locally on the CPU.

![SeatGuard Testing & Results dashboard showing the four simulated trial scenarios](docs/testing-dashboard.png)

The dashboard compares **face matching**, **face matching with tracking**, and **the full system with liveness** on the same input. It also exports each trial to CSV for review.

## Run on Windows

1. Download or clone this repository to a Windows x64 computer. Run **Setup SeatGuard.cmd** once with an internet connection to install Python and the libraries inside the project folder. The model files are included.
2. Open **Run SeatGuard.cmd**. In VS Code, use **Tasks → Run Task → SeatGuard: Run webcam app**.
3. Sit in your normal position with only your face visible. Click **Enroll owner** and follow the arrow above the mirrored preview. Turn slightly for side poses and keep both eyes visible.
4. Choose a separate 6–10 digit recovery PIN and save the profile. The workspace opens once the face and liveness checks pass.

On computers with multiple webcams, run `& ".\Run SeatGuard.cmd" --camera 1` from PowerShell or change the camera index in the VS Code task. Redo enrollment after substantially moving or replacing the camera. Use the **SeatGuard: Run simulated demo** task or `& ".\Run SeatGuard.cmd" --demo` for a clearly labeled simulation that works without enrollment or a webcam.

## Computer Vision features

| Feature | Implementation | What to show |
| --- | --- | --- |
| Face liveness | MiniFASNetV2 classifies an expanded webcam crop. Several high-confidence observations can unlock. Uncertain scores request a randomly chosen head turn and a return to center. | Compare a live face with a printed photo and a phone replay of the enrolled person. |
| Continuous face verification | YuNet detects faces. SFace aligns each face and produces an embedding. The mean of the two closest enrolled templates supplies the match score. | Leave the seat. Return and compare with a classmate sitting down. |
| Bystander privacy | A second face close to the desk zone causes the example notes to blur. The option is enabled by default. | Have someone lean in, then have them pass at a distance. Watch the preview and compare the two outcomes. |
| Calibrated desk zone | Enrollment records the seated face position and apparent size. An owner match outside that zone cannot unlock. | Stand in the background while a classmate sits in the desk zone. |
| Body tracking during occlusion | YOLOX-Nano detects people and ByteTrack supplies track IDs. A previously authenticated, unambiguous body track may keep the notes visible for up to about 1.35 seconds while the face is occluded. | Hold up a mug briefly. Replace the owner with someone else and compare. |
| Guided enrollment | Nine sufficiently sharp face templates across straight, left, and right poses. The straight samples also define the seat calibration. | Start enrollment in a blurred or dim view, then return to a clear view and complete each pose. |
| Camera quality | Brightness and contrast checks identify dark, flat, or overexposed views. Missing or stale frames also lock the workspace. | Cover the camera or dim the room, then restore the camera view. |
| Recovery PIN | A separate salted scrypt PIN gives a two-minute manual session. Five failed attempts in one app session cause a 30-second cooldown. | Cover the webcam, try a wrong PIN, then enter the correct PIN. Use **Lock** to end manual access early. |

Unlock requires a seated, matching face and liveness evidence. An unverified person in the seat locks an open session as soon as the app sees them. A brief absence can hide the notes while the app checks, and sustained loss of the owner locks the session. The exact time depends on camera speed and whether the tracker can still see the seated owner.

## Testing & Results

Open **Testing & Results** in the running app, or use the **SeatGuard: Open live Testing & Results** task in VS Code. The live tester uses the existing owner enrollment and webcam.

1. Choose what you will present to the camera. Use **Enrolled owner**, **Another person**, **Printed photo**, or **Phone video replay**. For photo or replay trials, use an image or clip of the enrolled owner.
2. Select a trial length and press **Start trial**. Start with the desk empty and present the subject after the three-second countdown if you want to time the arrival consistently. To measure a first lock as well, have the subject leave before the trial ends and let the camera continue running.
3. Watch each version's current decision. When the trial ends, select its row to see the reasons and any first-lock times. The table also shows time to first unlock. Both timestamps are measured from the end of the countdown.
4. After multiple trials, compare false accepts and false rejects for the three versions. Press **Export CSV** to save the full session, one row per trial per variant. Export before closing the app if you want to retain the results.

Each version reads the same observations. **Face only** accepts the best face match regardless of desk zone. **+ Tracking** adds the desk zone and the temporal checks. **+ Liveness** also adds passive liveness and, when needed, a head-turn challenge. A trial counts as accepted for a version if that version made its workspace visible at least once. An owner trial expects acceptance. The other three expect rejection. Trials with fewer than three usable observations or less than 0.38 seconds between the first and last usable observations are marked invalid and excluded from the error totals.

For a quick walkthrough, run **SeatGuard: Run Testing & Results demo** in VS Code or use `& ".\Run SeatGuard.cmd" --demo --testing --sample-set` from the project folder. This automatically runs four simulated trials. Sample data is labeled `simulation` in the CSV. A laptop webcam, enrollment, and recordings are unnecessary in this mode.

## Submission results

The [live results CSV](results/SeatGuard-Live-Trials.csv) contains one row per version for each of four observed webcam trials. The public copy uses generic input labels and includes outcomes, timings and usable frame counts.

| Live input | Face matching | Face + tracking | Face + tracking + liveness |
| --- | --- | --- | --- |
| Enrolled owner | Accepted | Accepted | Accepted |
| Owner photo | Accepted | Accepted | Rejected |
| Phone video replay | Accepted | Accepted | Rejected |
| Another person | Rejected | Rejected | Rejected |

The full version unlocked for the enrolled owner in 0.516 seconds. Across the three trials that expected rejection, face matching and face matching with tracking each produced two false accepts. The full version produced zero. These counts describe one webcam trial per input.

## Evaluation on recorded clips

Practice the live scenarios in the table. Record separate labeled trial clips with consenting participants if comparing accuracy. Capture owner trials in a different session than enrollment. Include normal and dim light, glasses or a side angle, several other people, a printed photo, and a phone replay. Keep those files local.

Create a JSON manifest beside your video folder. File paths are relative to the manifest.

```json
[
  {"file": "clips/owner-01.mp4", "label": "owner"},
  {"file": "clips/other-01.mp4", "label": "other"},
  {"file": "clips/print-01.mp4", "label": "print"},
  {"file": "clips/replay-01.mp4", "label": "replay"}
]
```

From the project directory, run:

```powershell
.\.runtime\python.exe -m seatguard.evaluate clips.json --output evaluation.csv
.\.runtime\python.exe -m unittest discover -s tests -v
```

The evaluator reports per-clip acceptance and first unlock time for face matching, face matching plus temporal decisions, and the full pipeline with liveness. Count owner clips rejected and other/print/replay clips accepted. Use a stopwatch or time markers in your live trials to record lock delay after leaving or swapping seats. The recorded comparison uses a fixed challenge direction for reproducibility, so test the interactive randomized head-turn prompt separately.

## Scope and models

The protected content is the example workspace within SeatGuard. Windows sign-in and laptop power remain under Windows control. A normal RGB camera cannot reliably distinguish every photo or replay. Measure performance in your room before making accuracy claims. The profile contains face embeddings and a salted PIN hash in `.seatguard/profile.json`. The runtime stores no video or audit snapshots.

The included models are pretrained. Owner enrollment creates local reference vectors and calibrates the seat geometry. It does not retrain those networks.

### Project layout

| Path | Contents |
| --- | --- |
| `seatguard/` | Webcam pipeline, access policy, desktop UI, trial dashboard, and video evaluation |
| `models/` | Pretrained ONNX weights, original license notices, and file checksums |
| `results/` | Live comparison CSV for the four submission trials |
| `tests/` | Checks for enrollment, workspace decisions, and benchmark export |
| `.vscode/tasks.json` | Webcam, simulated demo, and testing tasks |

- YuNet and SFace weights came from [OpenCV Zoo](https://github.com/opencv/opencv_zoo). The [YOLOX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) provided YOLOX-Nano.
- MiniFASNetV2 came from the [ONNX release](https://github.com/yakhyo/face-anti-spoofing/releases/tag/weights) based on [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing).
- Tracking uses [ByteTrack](https://arxiv.org/abs/2110.06864) through Supervision.
- Model notices and SHA-256 digests are included in `models/`.
