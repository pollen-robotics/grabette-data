# grabette-data

SLAM orchestration and LeRobot dataset generation for the GRABETTE project.

Takes raw episode recordings (video + IMU) from [Grabette](https://github.com/SteveNguyen/grabette), runs ORB-SLAM3 in Docker to produce camera trajectories, and converts everything into a [LeRobot v3](https://huggingface.co/docs/lerobot) dataset (Parquet + MP4) ready for policy training.

> **Output convention (non-negotiable).** Every per-frame pose in the produced
> LeRobot dataset is the **camera-site SE(3) in a Z-up gravity-aligned world
> frame**. The downstream lerobot training pipeline builds 11D action deltas
> as `R[t].T @ Δpos_world` and `R[t].T @ R[t+1]` — camera-local at time t —
> so the pose stored here must be the camera frame, not whatever the
> underlying tracker reported natively. The branches in this repo differ in
> how they reach that frame; see "Tracking source" below.

## Data flow

```
Episode directory (from Grabette)
├── raw_video.mp4          1296x972 @ ~46fps
├── imu_data.json          ACCL 200Hz, GYRO 200Hz, ANGL 100Hz
└── metadata.json

    │  create_map.py / batch_slam.py
    ▼

├── imu_data_resampled.json     uniform 200Hz, ANGL stripped
├── slam_mask.png               device body mask
├── slam_metadata.json          SLAM run info (method, tracking %, map file...)
├── map/map_atlas.osa           SLAM map (pass 1, mapping video only)
├── mapping_camera_trajectory.csv   full trajectory (pass 2, mapping video only)
├── camera_trajectory.csv       trajectory (episodes)
├── gravity.csv                 3x3 rotation matrix
└── biases.csv                  IMU biases

    │  generate_dataset.py
    ▼

LeRobot v3 dataset/
├── meta/info.json, stats.json, tasks.parquet, episodes/
├── data/chunk-NNN/file-NNN.parquet
└── videos/observation.images.cam0/chunk-NNN/file-NNN.mp4
```

## Setup

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this-repo>
cd grabette-data
uv sync
```

The SLAM step requires Docker with the pre-built ORB-SLAM3 image:

```bash
docker pull pollenrobotics/orbslam3-headless
```

## Quick start

Standard workflow for processing a new dataset:

```bash
# 0. (Optional) Check calibration on a new device
uv run python scripts/check_calibration.py \
  --video /path/to/charuco_video.mp4

# 1. Create map from the mapping video
uv run python scripts/create_map.py \
  -i ~/data/dataset/mapping \
  --retries 3

# 2. Batch localize all episodes (with automatic mapping retry)
uv run python scripts/batch_slam.py \
  -i ~/data/dataset \
  -m ~/data/dataset/mapping/map/map_atlas.osa \
  -n 4

# 3. (Optional) Visualize a trajectory
uv run python scripts/visualize_trajectory.py ~/data/dataset/some_episode

# 4. Generate LeRobot dataset
uv run python scripts/generate_dataset.py \
  -i ~/data/dataset \
  --repo_id user/dataset-name \
  --task "task description" \
  --root ~/lerobot_datasets

# 5. Push to HuggingFace Hub
uv run python scripts/push_to_hub.py \
  --repo_id user/dataset-name \
  --root ~/lerobot_datasets
```

## Usage details

### 1. Check calibration (optional)

Verify that existing camera intrinsics fit a new device by detecting ChArUco corners and computing fisheye reprojection error. Useful when assembling a new device with the same lens model.

```bash
uv run python scripts/check_calibration.py \
  --video /path/to/charuco_video.mp4
```

Thresholds: median < 1.0px = good, 1.0–2.0px = marginal, > 2.0px = recalibrate.

### 2. Create map from a mapping video

Runs two-pass SLAM: pass 1 builds the map (with retries), pass 2 re-localizes against it to recover initialization frames.

```bash
uv run python scripts/create_map.py \
  -i ~/data/dataset/mapping \
  --retries 3
```

Outputs in the episode directory: `map/map_atlas.osa`, `mapping_camera_trajectory.csv`, `gravity.csv`, `biases.csv`.

Multiple retries are recommended (default 3) since ORB-SLAM3 is non-deterministic — each attempt explores a different optimization path, and the best map is kept. More retries = better chance of a high-quality map.

### 3. Batch localization

Localize multiple episode videos against an existing map. Runs parallel Docker containers.

```bash
uv run python scripts/batch_slam.py \
  -i ~/data/dataset \
  -m ~/data/dataset/mapping/map/map_atlas.osa \
  -n 4
```

Batch SLAM runs in two phases:

1. **Localization** — each episode localizes against the shared map. If SLAM loses tracking and resets the map (unrecoverable in localization-only mode), the container is killed immediately instead of hanging until timeout.

2. **Mapping retry** — episodes that failed localization or tracked below `--min_tracking_pct` (default 50%) are retried in full mapping mode. SLAM builds its own map from scratch for these episodes. The trajectory will be in its own coordinate frame (not the shared map's), but still usable for per-episode pose data.

Each episode gets a `slam_metadata.json` recording the method used, tracking stats, map file, and retry history.

Options:
- `--min_tracking_pct 50.0` — retry threshold (default 50%)
- `--no-retry` — disable mapping retry (localization only)
- `--max_lost_frames 60` — terminate localization after N consecutive lost frames

### Frame rate and resolution

By default, SLAM processes at **native resolution (1296x972)** and **25fps** (`--frame_skip 2`), which gives better tracking than the previous 960x720 @ 50fps. The 50fps recording is preserved — decimation happens at processing time.

- **25fps (default)**: wider baseline between frames improves triangulation and map quality. Best for typical manipulation speeds.
- **50fps** (`--frame_skip 1`): use when recording fast motions where 25fps might cause blur between frames.

The previous 960x720 settings are available as a fallback: `-s config/rpi_bmi088_slam_settings_960x720.yaml`.

### Deterministic mode

ORB-SLAM3's LocalMapping thread runs asynchronously, which means keyframe decisions can vary between runs due to race conditions. The `--deterministic` flag forces tracking to wait for LocalMapping to finish after every frame, making results fully reproducible.

```bash
# Deterministic map creation (single attempt, no retries needed)
uv run python scripts/create_map.py \
  -i ~/data/dataset/mapping \
  --deterministic

# Deterministic batch localization
uv run python scripts/batch_slam.py \
  -i ~/data/dataset \
  -m ~/data/dataset/mapping/map/map_atlas.osa \
  --deterministic
```

Trade-offs:
- **Slower**: tracking blocks on LocalMapping after each frame instead of running in parallel
- **Reproducible**: identical results across runs — no need for retries since results don't vary
- **Simpler**: `create_map` with `--deterministic` forces `retries=0` and `parallel=1`

Deterministic mode gives LocalMapping unlimited time to optimize each keyframe before the next frame arrives, so map quality should be equal or better than normal mode. Normal mode with retries compensates for its randomness by running multiple attempts and keeping the best — deterministic mode doesn't need this since it converges to the same result every time.

### 4. Generate LeRobot dataset

Converts SLAM trajectories + raw data into a LeRobot v3 dataset.

```bash
uv run python scripts/generate_dataset.py \
  --input_dir ~/data/dataset \
  --repo_id myuser/grabette-demo \
  --task "cup manipulation" \
  --root ~/lerobot_datasets
```

#### Dataset features

| Feature | dtype | shape | Source |
|---------|-------|-------|--------|
| `observation.images.cam0` | video | (3, 720, 960) | raw_video.mp4 (resized) |
| `observation.pose` | float32 | (6,) | trajectory: [x, y, z, ax, ay, az] |
| `observation.joints` | float32 | (2,) | ANGL stream: [proximal, distal] rad |
| `action` | float32 | (2,) | joints[t+1] (next-step angle) |

`observation.pose` is the **camera-site** SE(3) in a Z-up gravity-aligned
world. Position is in meters; orientation is axis-angle. The downstream
training pipeline expands this into 11D camera-local deltas.

#### Tracking source

`generate_dataset.py` reads from `camera_trajectory.csv` (or
`mapping_camera_trajectory.csv` as a fallback). What writes that file
depends on the branch:

| Branch                 | Tracker             | Produces `camera_trajectory.csv` how?                                         |
|------------------------|---------------------|-------------------------------------------------------------------------------|
| `main` (RPi+IMU SLAM)  | ORB-SLAM3           | `create_map.py` + `batch_slam.py` — directly the camera-site pose.            |
| `rgbd` (OAK-D SLAM)    | OAK-D SLAM          | `scripts/rgbd_slam/*` — directly the camera-site pose.                        |
| `quest`                | Quest right-hand controller | **Two-step**: see "Quest workflow" below — `r_hand_traj.json` is the controller pose, NOT the camera pose. |

##### Quest workflow (when using the quest-branch Grabette)

The Quest reports the right-hand controller pose. The controller is rigidly
mounted on the Grabette body, but at a non-trivial rotation/translation; the
controller frame is therefore **not** the camera frame. A one-time
calibration captures the rigid controller→camera transform (Umeyama
position alignment + mean orientation offset, fitted against a SLAM
trajectory from the same device), saved to
`config/quest_to_camera_calibration.json`. The transform is:

```
p_cam = scale * R_world @ p_quest + t
R_cam = R_world @ R_quest @ R_body
```

Apply it to every episode before `generate_dataset.py`:

```bash
uv run python scripts/batch_transform_quest.py \
    -i ~/data/dataset \
    -c config/quest_to_camera_calibration.json
```

This writes `camera_trajectory.csv` + `slam_metadata.json` per episode. If
you forget this step, `generate_dataset.py` will either (a) refuse to run
because no `camera_trajectory.csv` exists, or (b) silently use a SLAM CSV
from a previous run that may not be from this device — neither is what
you want. Quick sanity check after the transform: open
`camera_trajectory.csv` and confirm that the rotation, when rendered as a
3×3 matrix, has its third column pointing along the direction the camera
is *looking* at that frame (OpenCV optical-axis convention).

To compute the calibration for a new device (one-off), use
`transform_quest_trajectory.py --slam <slam_csv> --quest <hand_json> --save-calibration <out>.json`
on an episode where both SLAM and Quest were recorded simultaneously.

### 5. Push dataset to Hugging Face Hub

```bash
# Login (one-time)
huggingface-cli login

# Push
uv run python scripts/push_to_hub.py \
  --repo_id pollenrobotics/grabette-demo \
  --root ~/lerobot_datasets

# Or as private
uv run python scripts/push_to_hub.py \
  --repo_id pollenrobotics/grabette-demo \
  --root ~/lerobot_datasets \
  --private
```

### 6. Visualize trajectory

Interactive 3D visualization with [Rerun](https://rerun.io/): trajectory, camera frustum, video overlay, and IMU time series.

```bash
uv run python scripts/visualize_trajectory.py ~/data/dataset/mapping_session
uv run python scripts/visualize_trajectory.py ~/data/dataset/mapping_session --video-skip 1
```

## Project structure

```
grabette-data/
├── pyproject.toml
├── config/
│   └── rpi_bmi088_slam_settings.yaml   # SLAM settings for RPi camera + BMI088
├── grabette_data/
│   ├── imu.py           # IMU deduplication + resampling to uniform 200Hz
│   ├── mask.py          # Device body mask polygon (auto-scales to resolution)
│   ├── slam.py          # Docker SLAM orchestration (run_slam, create_map, batch_slam)
│   ├── trajectory.py    # CSV parsing, quaternion→axis-angle, ANGL interpolation
│   └── dataset.py       # LeRobot v3 dataset builder
├── scripts/
│   ├── check_calibration.py      # CLI: verify intrinsics on new device
│   ├── create_map.py             # CLI: two-pass mapping
│   ├── batch_slam.py             # CLI: batch localization + mapping retry
│   ├── generate_dataset.py       # CLI: SLAM outputs → LeRobot v3
│   ├── push_to_hub.py            # CLI: upload dataset to Hugging Face Hub
│   └── visualize_trajectory.py   # CLI: Rerun 3D visualization
└── test_data/
    └── grabette9/                # Test episode (raw_video.mp4 + imu_data.json)
```

## Hardware

- **Camera**: Raspberry Pi camera module, 1296x972 @ 50fps, fisheye lens (KannalaBrandt8)
- **IMU**: BMI088 (Bosch), 200Hz, raw gyro + accel
- **Mounting**: back-to-back, camera and IMU centers aligned along z-axis, 11.15mm apart
- **Angle sensors**: two joint encoders at 100Hz (proximal + distal)
