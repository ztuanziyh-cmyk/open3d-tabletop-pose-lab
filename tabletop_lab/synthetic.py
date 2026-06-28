from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

from tabletop_lab.config import PipelineConfig
from tabletop_lab.io_utils import write_json, write_point_cloud


@dataclass(frozen=True)
class SyntheticSceneResult:
    scene_raw: o3d.geometry.PointCloud
    object_model: o3d.geometry.PointCloud
    target_object_observed: o3d.geometry.PointCloud
    ground_truth: dict


def generate_synthetic_scene(config: PipelineConfig) -> SyntheticSceneResult:
    rng = np.random.default_rng(config.seed)
    o3d.utility.random.seed(config.seed)

    _table_mesh = create_table_mesh(config)
    target_mesh = create_asymmetric_target_mesh()
    target_pose = target_pose_for_seed(config.seed, config.table_top_z)
    target_center = transform_points(np.array([[0.0, 0.0, 0.07]]), target_pose)[0]

    source_model = sample_visible_target_model(target_mesh, config.object_points, rng)
    source_model.paint_uniform_color([1.00, 0.45, 0.05])
    target_observed = o3d.geometry.PointCloud(source_model)
    target_observed.transform(target_pose)
    add_point_noise(target_observed, config.noise_std, rng)
    target_observed.paint_uniform_color([0.85, 0.15, 0.10])

    table_cloud = sample_table_top(config, rng)
    table_cloud.paint_uniform_color([0.55, 0.43, 0.31])

    scene = o3d.geometry.PointCloud()
    scene += table_cloud
    scene += target_observed

    distractor_centers: list[list[float]] = []
    distractor_poses: list[list[list[float]]] = []
    for index in range(config.num_distractors):
        mesh, pose, center = make_distractor(index, config, rng)
        distractor_cloud = sample_mesh(mesh, config.distractor_points, rng)
        distractor_cloud.transform(pose)
        add_point_noise(distractor_cloud, config.noise_std, rng)
        distractor_cloud.paint_uniform_color(distractor_color(index))
        scene += distractor_cloud
        distractor_centers.append(center.tolist())
        distractor_poses.append(pose.tolist())

    ground_truth = {
        "seed": config.seed,
        "noise_std": config.noise_std,
        "main_object_pose_4x4": target_pose.tolist(),
        "main_object_center": target_center.tolist(),
        "distractor_centers": distractor_centers,
        "distractor_poses": distractor_poses,
        "scene_scale_info": {
            "units": "meters",
            "table_size_xyz": list(config.table_size),
            "table_top_z": config.table_top_z,
            "target_model_frame": "local asymmetric model frame, base centered at z=0",
            "target_nominal_center_local": [0.0, 0.0, 0.07],
        },
    }

    return SyntheticSceneResult(
        scene_raw=scene,
        object_model=source_model,
        target_object_observed=target_observed,
        ground_truth=ground_truth,
    )


def save_synthetic_outputs(result: SyntheticSceneResult, output_dir: Path) -> None:
    write_point_cloud(output_dir / "object_model.ply", result.object_model)
    write_point_cloud(output_dir / "target_object_observed.ply", result.target_object_observed)
    write_point_cloud(output_dir / "scene_raw.ply", result.scene_raw)
    write_json(output_dir / "ground_truth.json", result.ground_truth)


def create_table_mesh(config: PipelineConfig) -> o3d.geometry.TriangleMesh:
    size_x, size_y, size_z = config.table_size
    mesh = o3d.geometry.TriangleMesh.create_box(width=size_x, height=size_y, depth=size_z)
    mesh.translate([-size_x / 2.0, -size_y / 2.0, config.table_top_z - size_z])
    mesh.compute_vertex_normals()
    return mesh


def create_asymmetric_target_mesh() -> o3d.geometry.TriangleMesh:
    parts = [
        box_mesh((0.16, 0.10, 0.04), (0.00, 0.00, 0.02)),
        box_mesh((0.05, 0.05, 0.10), (-0.045, 0.025, 0.09)),
        box_mesh((0.09, 0.035, 0.035), (0.035, -0.025, 0.075)),
        box_mesh((0.03, 0.025, 0.06), (0.060, 0.035, 0.070)),
    ]
    mesh = o3d.geometry.TriangleMesh()
    for part in parts:
        mesh += part
    mesh.compute_vertex_normals()
    return mesh


def make_distractor(
    index: int,
    config: PipelineConfig,
    rng: np.random.Generator,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, np.ndarray]:
    positions = [
        np.array([-0.28, -0.16, config.table_top_z]),
        np.array([0.27, 0.19, config.table_top_z]),
        np.array([-0.18, 0.22, config.table_top_z]),
        np.array([0.34, -0.18, config.table_top_z]),
    ]
    base = positions[index % len(positions)].copy()
    base[:2] += rng.normal(0.0, 0.015, size=2)

    if index % 3 == 0:
        mesh = o3d.geometry.TriangleMesh.create_box(width=0.09, height=0.07, depth=0.08)
        mesh.translate([-0.045, -0.035, 0.0])
        center_z = 0.04
    elif index % 3 == 1:
        mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=0.045, height=0.09, resolution=32)
        mesh.translate([0.0, 0.0, 0.045])
        center_z = 0.045
    else:
        mesh = o3d.geometry.TriangleMesh.create_box(width=0.07, height=0.11, depth=0.055)
        mesh.translate([-0.035, -0.055, 0.0])
        center_z = 0.0275

    yaw = float(rng.uniform(-math.pi, math.pi))
    pose = make_pose(base[0], base[1], config.table_top_z, yaw)
    pose[2, 3] = config.table_top_z
    mesh.compute_vertex_normals()

    center = np.array([base[0], base[1], config.table_top_z + center_z])
    return mesh, pose, center


def target_pose_for_seed(seed: int, table_top_z: float) -> np.ndarray:
    yaw = math.radians(28.0 + (seed % 9) * 4.0)
    return make_pose(0.12, -0.07, table_top_z, yaw)


def make_pose(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    pose = np.eye(4)
    pose[:3, :3] = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    pose[:3, 3] = [x, y, z]
    return pose


def box_mesh(size: tuple[float, float, float], center: tuple[float, float, float]) -> o3d.geometry.TriangleMesh:
    width, height, depth = size
    mesh = o3d.geometry.TriangleMesh.create_box(width=width, height=height, depth=depth)
    mesh.translate([center[0] - width / 2.0, center[1] - height / 2.0, center[2] - depth / 2.0])
    mesh.compute_vertex_normals()
    return mesh


def sample_mesh(
    mesh: o3d.geometry.TriangleMesh,
    point_count: int,
    rng: np.random.Generator,
) -> o3d.geometry.PointCloud:
    # Open3D mesh sampling uses its own RNG; random subsampling below keeps the final
    # count stable while the rest of the pipeline is seed controlled.
    dense = mesh.sample_points_uniformly(number_of_points=point_count * 2)
    if len(dense.points) > point_count:
        indices = rng.choice(len(dense.points), size=point_count, replace=False)
        dense = dense.select_by_index(indices.tolist())
    return dense


def sample_visible_target_model(
    mesh: o3d.geometry.TriangleMesh,
    point_count: int,
    rng: np.random.Generator,
) -> o3d.geometry.PointCloud:
    dense = mesh.sample_points_uniformly(number_of_points=point_count * 4)
    points = np.asarray(dense.points)
    visible_indices = np.flatnonzero(points[:, 2] > 0.012)
    if len(visible_indices) < point_count:
        raise RuntimeError(
            "Target model sampling produced too few visible points above the table contact patch."
        )
    selected = rng.choice(visible_indices, size=point_count, replace=False)
    return dense.select_by_index(selected.tolist())


def sample_table_top(
    config: PipelineConfig,
    rng: np.random.Generator,
) -> o3d.geometry.PointCloud:
    size_x, size_y, _ = config.table_size
    x = rng.uniform(-size_x / 2.0, size_x / 2.0, size=config.table_points)
    y = rng.uniform(-size_y / 2.0, size_y / 2.0, size=config.table_points)
    z = np.full(config.table_points, config.table_top_z)
    points = np.column_stack([x, y, z])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def add_point_noise(
    cloud: o3d.geometry.PointCloud,
    noise_std: float,
    rng: np.random.Generator,
) -> None:
    if noise_std <= 0.0:
        return
    points = np.asarray(cloud.points)
    points += rng.normal(0.0, noise_std, size=points.shape)
    cloud.points = o3d.utility.Vector3dVector(points)


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    return (transform @ homogeneous.T).T[:, :3]


def distractor_color(index: int) -> list[float]:
    colors = [
        [0.10, 0.55, 0.20],
        [0.15, 0.35, 0.90],
        [0.90, 0.55, 0.10],
        [0.55, 0.20, 0.70],
    ]
    return colors[index % len(colors)]
