from __future__ import annotations

import argparse
from pathlib import Path

import open3d as o3d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open one saved Open3D point cloud.")
    parser.add_argument("--file", type=Path, required=True, help="Path to a .ply point cloud.")
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Load and print point count without opening the interactive viewer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.file

    if not path.exists():
        raise FileNotFoundError(f"Point cloud file does not exist: {path}")
    if path.suffix.lower() != ".ply":
        raise ValueError(f"Expected a .ply file, got: {path}")

    cloud = o3d.io.read_point_cloud(str(path))
    if cloud.is_empty():
        raise ValueError(f"Open3D loaded an empty point cloud: {path}")

    print(f"Loaded: {path}")
    print(f"Point count: {len(cloud.points)}")

    if not args.no_window:
        o3d.visualization.draw_geometries([cloud], window_name=str(path))


if __name__ == "__main__":
    main()
