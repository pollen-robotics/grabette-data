#!/usr/bin/env python3
"""
Visualize OAK-D RGBD SLAM trajectory using Rerun.

Usage:
    uv run python scripts/rgbd_slam/visualize_rgbd_trajectory.py <episode_dir>
    uv run python scripts/rgbd_slam/visualize_rgbd_trajectory.py <episode_dir> --video-skip 3
"""

import sys
import time
from pathlib import Path

import click
import cv2
import numpy as np
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation



def _load_oak_imu(oak_dir: Path) -> dict | None:
    """Load IMU from OAK imu_acc.csv / imu_gyro.csv (timestamp_ns, x, y, z)."""
    acc_path = oak_dir / "imu_acc.csv"
    gyro_path = oak_dir / "imu_gyro.csv"
    if not acc_path.is_file() or not gyro_path.is_file():
        return None

    def _read(path):
        samples = []
        with open(path) as f:
            next(f)  # skip header
            for line in f:
                p = line.strip().split(',')
                if len(p) < 4:
                    continue
                samples.append({
                    'timestamp': float(p[0]) * 1e-9,
                    'value': [float(p[1]), float(p[2]), float(p[3])],
                })
        return samples

    accel = _read(acc_path)
    gyro = _read(gyro_path)
    if not accel and not gyro:
        return None
    return {'accel': accel, 'gyro': gyro}


def _log_oak_imu(imu_data: dict, t0: float):
    rr.log("imu/accelerometer/x", rr.SeriesLines(colors=[255, 0, 0], names="accel_x"), static=True)
    rr.log("imu/accelerometer/y", rr.SeriesLines(colors=[0, 255, 0], names="accel_y"), static=True)
    rr.log("imu/accelerometer/z", rr.SeriesLines(colors=[0, 0, 255], names="accel_z"), static=True)
    rr.log("imu/gyroscope/x", rr.SeriesLines(colors=[255, 128, 0], names="gyro_x"), static=True)
    rr.log("imu/gyroscope/y", rr.SeriesLines(colors=[128, 255, 0], names="gyro_y"), static=True)
    rr.log("imu/gyroscope/z", rr.SeriesLines(colors=[0, 128, 255], names="gyro_z"), static=True)

    for s in imu_data['accel']:
        rr.set_time("time", timestamp=s['timestamp'] - t0)
        v = s['value']
        rr.log("imu/accelerometer/x", rr.Scalars(float(v[0])))
        rr.log("imu/accelerometer/y", rr.Scalars(float(v[1])))
        rr.log("imu/accelerometer/z", rr.Scalars(float(v[2])))

    for s in imu_data['gyro']:
        rr.set_time("time", timestamp=s['timestamp'] - t0)
        v = s['value']
        rr.log("imu/gyroscope/x", rr.Scalars(float(v[0])))
        rr.log("imu/gyroscope/y", rr.Scalars(float(v[1])))
        rr.log("imu/gyroscope/z", rr.Scalars(float(v[2])))



@click.command()
@click.argument('episode_dir', type=click.Path(exists=True))
@click.option('--show-video/--no-video', default=True, help='Show camera frames')
@click.option('--video-skip', default=5, help='Show every Nth frame')
@click.option('--app-id', default='grabette_viz', help='Rerun application ID')
def main(episode_dir, show_video, video_skip, app_id):
    """Visualize OAK SLAM trajectory from a processed episode directory."""
    episode_dir = Path(episode_dir)
    oak_dir = episode_dir / "oak"

    traj_csv = episode_dir / "camera_trajectory.csv"
    if not traj_csv.exists():
        print(f"Error: No camera_trajectory.csv in {episode_dir}")
        sys.exit(1)

    # --- Load trajectory ---
    print(f"Loading trajectory from {traj_csv.name}...")
    df_all = pd.read_csv(traj_csv)
    df_valid = df_all[~df_all['is_lost'].astype(bool)].copy()
    n_total, n_tracked = len(df_all), len(df_valid)

    print(f"\n=== SLAM Statistics ===")
    print(f"  Frames:   {n_tracked}/{n_total} tracked ({100*n_tracked/n_total:.1f}%)")
    print(f"  Lost:     {n_total - n_tracked} frames")
    if n_tracked > 0:
        duration = df_valid.iloc[-1]['timestamp'] - df_valid.iloc[0]['timestamp']
        print(f"  Duration: {duration:.2f}s")

    positions = df_valid[['x', 'y', 'z']].to_numpy().copy()
    quaternions = df_valid[['q_x', 'q_y', 'q_z', 'q_w']].to_numpy().copy()

    if n_tracked == 0:
        print("Error: No valid poses found!")
        sys.exit(1)

    print(f"\n=== Trajectory Statistics ===")
    for ax, name in enumerate(['X', 'Y', 'Z']):
        lo, hi = positions[:, ax].min(), positions[:, ax].max()
        print(f"  {name}: [{lo:.4f}, {hi:.4f}]  range={hi-lo:.4f}")
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    print(f"  Total path length: {np.sum(distances):.3f} m")
    print(f"  Displacement:      {np.linalg.norm(positions[-1] - positions[0]):.3f} m\n")

    # Normalize timestamps to start from 0 so Rerun timeline is readable
    t0 = float(df_all['timestamp'].iloc[0])
    df_all = df_all.copy()
    df_all['timestamp'] = df_all['timestamp'] - t0

    # --- Load OAK IMU ---
    imu_data = _load_oak_imu(oak_dir) if oak_dir.is_dir() else None
    if imu_data:
        print(f"IMU: {len(imu_data['accel'])} accel, {len(imu_data['gyro'])} gyro samples")
    else:
        print("IMU: not found (expected oak/imu_acc.csv and oak/imu_gyro.csv)")

    # --- Open raw video ---
    video_path = episode_dir / "raw_video.mp4"
    print(f"Looking for video at: {video_path}  (exists={video_path.exists()})")
    video_cap = None
    video_fps = None
    if show_video and video_path.exists():
        video_cap = cv2.VideoCapture(str(video_path))
        if not video_cap.isOpened():
            print("Warning: Could not open raw_video.mp4")
            video_cap = None
        else:
            video_fps = video_cap.get(cv2.CAP_PROP_FPS)
            n_vframes = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vid_w = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Video: {n_vframes} frames at {video_fps:.2f} fps ({vid_w}x{vid_h})")
    elif show_video:
        print("Video: raw_video.mp4 not found, camera feed disabled")

    # --- Initialize Rerun ---
    rr.init(app_id, spawn=True)
    time.sleep(0.5)

    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    if imu_data:
        print("Logging IMU data...")
        _log_oak_imu(imu_data, t0)

    # --- Blueprint ---
    try:
        top_views = [rrb.Spatial3DView(name="3D View", origin="/world")]
        if video_cap is not None:
            top_views.append(rrb.Spatial2DView(name="Camera", origin="/camera_feed"))
        bottom_views = []
        if imu_data:
            bottom_views.append(rrb.TimeSeriesView(name="Accelerometer", origin="/imu/accelerometer"))
            bottom_views.append(rrb.TimeSeriesView(name="Gyroscope", origin="/imu/gyroscope"))

        if bottom_views:
            blueprint = rrb.Blueprint(
                rrb.Vertical(rrb.Horizontal(*top_views), rrb.Horizontal(*bottom_views))
            )
        else:
            blueprint = rrb.Blueprint(rrb.Horizontal(*top_views))
        rr.send_blueprint(blueprint)
    except Exception as e:
        print(f"Warning: Could not send blueprint: {e}")

    # --- Static elements ---
    axis_len = 0.5
    rr.log("world/axes", rr.Arrows3D(
        origins=[[0, 0, 0]] * 3,
        vectors=[[axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ), static=True)
    rr.log("world/trajectory_full", rr.LineStrips3D(positions, colors=[0, 255, 0]), static=True)
    rr.log("world/start", rr.Points3D(positions[0], colors=[0, 255, 0], radii=0.01), static=True)
    rr.log("world/end", rr.Points3D(positions[-1], colors=[255, 0, 0], radii=0.01), static=True)

    # --- Build pose lookup ---
    pose_map = {}
    for _, row in df_valid.iterrows():
        pose_map[int(row['frame_idx'])] = {
            'pos': np.array([row['x'], row['y'], row['z']]),
            'quat': np.array([row['q_x'], row['q_y'], row['q_z'], row['q_w']]),
        }

    # --- Animate ---
    print(f"Visualizing {n_total} frames (skip={video_skip})...")
    trajectory_so_far = []
    cam_axis_len = 0.1

    for frame_i in range(n_total):
        if frame_i % video_skip != 0:
            continue

        row = df_all.iloc[frame_i]
        frame_idx = int(row['frame_idx'])
        t = float(row['timestamp'])
        rr.set_time("time", timestamp=t)

        if frame_idx in pose_map:
            p = pose_map[frame_idx]
            pos, quat = p['pos'], p['quat']

            rr.log("world/camera", rr.Transform3D(translation=pos.tolist(), quaternion=quat.tolist()))
            rr.log("world/current_position", rr.Points3D(pos, colors=[255, 0, 0], radii=0.005))

            trajectory_so_far.append(pos)
            if len(trajectory_so_far) > 1:
                rr.log("world/trajectory_history",
                       rr.LineStrips3D(np.array(trajectory_so_far), colors=[0, 128, 255]))

            rot = Rotation.from_quat(quat)
            rr.log("world/camera_axes", rr.Arrows3D(
                origins=[pos, pos, pos],
                vectors=[rot.apply([cam_axis_len, 0, 0]),
                         rot.apply([0, cam_axis_len, 0]),
                         rot.apply([0, 0, cam_axis_len])],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            ))

        if video_cap is not None:
            vframe_idx = int(t * video_fps)
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, vframe_idx)
            ret, frame = video_cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(
                    cv2.resize(frame, (648, 486), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                rr.log("camera_feed", rr.Image(frame_rgb))

        if frame_i % (video_skip * 10) == 0:
            n_vframes_logged = frame_i // video_skip + 1
            print(f"  Frame {frame_i}/{n_total}  video_idx={int(t * video_fps) if video_cap else '-'}  logged={n_vframes_logged}", end='\r')

    print(f"\nVisualization complete.")
    print(f"  Green line: full trajectory (static)")
    print(f"  Blue line:  trajectory up to current time")
    print(f"  RGB arrows: camera X/Y/Z axes")

    if video_cap is not None:
        video_cap.release()

    print("\nPress Ctrl+C to exit...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
