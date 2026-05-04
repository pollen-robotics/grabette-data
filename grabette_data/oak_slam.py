"""OAK-D SR offline VSLAM via Docker (pollenrobotics/oak-vslam image)."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from grabette_data.slam import SlamResult

DEFAULT_DOCKER_IMAGE = "pollenrobotics/oak-vslam"


def _integrate_deltas(delta_df: pd.DataFrame) -> pd.DataFrame:
    """Integrate frame-to-frame delta poses into absolute poses.

    Input columns: timestamp_s, dx, dy, dz, dqx, dqy, dqz, dqw, lost, ...
    Output columns match the ORB-SLAM3 trajectory CSV format so the rest of
    the pipeline (trajectory.py, generate_dataset.py) can consume it unchanged.

    Lost frames hold the last known absolute pose (no motion accumulated
    when tracking fails).
    """
    n = len(delta_df)
    positions = np.zeros((n, 3))
    quaternions = np.zeros((n, 4))  # scipy convention: (x, y, z, w)

    abs_pos = np.zeros(3)
    abs_rot = Rotation.identity()

    for i, row in enumerate(delta_df.itertuples(index=False)):
        if not row.lost:
            d_t = np.array([row.dx, row.dy, row.dz])
            d_r = Rotation.from_quat([row.dqx, row.dqy, row.dqz, row.dqw])
            # SE3 composition: T_i = T_{i-1} * delta_i
            abs_pos = abs_pos + abs_rot.apply(d_t)
            abs_rot = abs_rot * d_r

        positions[i] = abs_pos
        quaternions[i] = abs_rot.as_quat()

    return pd.DataFrame({
        "frame_idx": np.arange(n),
        "timestamp": delta_df["timestamp_s"].values,
        "state": 2,
        "is_lost": delta_df["lost"].values,
        "is_keyframe": 0,
        "x": positions[:, 0],
        "y": positions[:, 1],
        "z": positions[:, 2],
        "q_x": quaternions[:, 0],
        "q_y": quaternions[:, 1],
        "q_z": quaternions[:, 2],
        "q_w": quaternions[:, 3],
    })


def run_oak_slam(
    episode_dir: Path,
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    output_csv: str = "camera_trajectory.csv",
    show_progress: bool = True,
) -> SlamResult:
    """Run offline_vslam (via Docker) on the oak/ subdir of an episode directory.

    Produces <episode_dir>/<output_csv> with absolute poses in the standard
    trajectory format (frame_idx, timestamp, state, is_lost, is_keyframe,
    x, y, z, q_x, q_y, q_z, q_w).

    The Docker image must be built once with:
        docker build -t pollenrobotics/oak-vslam docker/oak_vslam/

    Args:
        episode_dir: directory containing oak/ with frames, depth, IMU CSVs, calib
        docker_image: Docker image name
        output_csv: trajectory output filename (inside episode_dir)
        show_progress: print Docker stdout in real time

    Returns:
        SlamResult with tracking statistics
    """
    episode_dir = Path(episode_dir).absolute()
    oak_dir = episode_dir / "oak"

    if not oak_dir.is_dir():
        raise FileNotFoundError(f"No oak/ subdir in {episode_dir}")

    poses_path = oak_dir / "poses.csv"
    cmd = [
        "docker", "run", "--rm",
        "--volume", f"{oak_dir}:/data",
        docker_image,
        "/data", "/data/poses.csv",
    ]

    if show_progress:
        print(f"Running OAK SLAM on {episode_dir.name}...")

    log_path = episode_dir / "oak_slam_stdout.txt"
    returncode = -1
    try:
        with open(log_path, "w") as f_log:
            proc = subprocess.run(
                cmd,
                stdout=None if show_progress else f_log,
                stderr=subprocess.STDOUT if not show_progress else None,
                text=True,
                check=False,
            )
        returncode = proc.returncode
    except Exception as e:
        print(f"  OAK SLAM error: {e}")
        return SlamResult(
            returncode=-1, total_frames=0, tracked_frames=0, trajectory_path=None
        )

    if not poses_path.is_file():
        print(f"  OAK SLAM produced no poses.csv (rc={returncode})")
        return SlamResult(
            returncode=returncode, total_frames=0, tracked_frames=0, trajectory_path=None
        )

    delta_df = pd.read_csv(poses_path)
    abs_df = _integrate_deltas(delta_df)

    traj_path = episode_dir / output_csv
    abs_df.to_csv(traj_path, index=False)

    total = len(abs_df)
    tracked = int((~abs_df["is_lost"].astype(bool)).sum())

    if show_progress:
        pct = 100.0 * tracked / total if total else 0.0
        print(f"  Tracking: {tracked}/{total} ({pct:.1f}%)")

    return SlamResult(
        returncode=returncode,
        total_frames=total,
        tracked_frames=tracked,
        trajectory_path=traj_path,
    )
