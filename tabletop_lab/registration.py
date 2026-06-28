from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

from tabletop_lab.config import PipelineConfig
from tabletop_lab.io_utils import write_json, write_point_cloud
from tabletop_lab.visualization import make_final_alignment_cloud


@dataclass(frozen=True)
class RegistrationResult:
    ransac_transformation: np.ndarray
    icp_transformation: np.ndarray
    ransac_fitness: float
    ransac_inlier_rmse: float
    icp_fitness: float
    icp_inlier_rmse: float
    estimated_pose_info: dict
    final_alignment: o3d.geometry.PointCloud


def register_model_to_target(
    source_model: o3d.geometry.PointCloud,
    target_cluster: o3d.geometry.PointCloud,
    config: PipelineConfig,
    output_dir: Path,
) -> RegistrationResult:
    if source_model.is_empty():
        raise ValueError("Cannot register because source model is empty.")
    if target_cluster.is_empty():
        raise ValueError("Cannot register because target cluster is empty.")

    source_down, source_fpfh = preprocess_point_cloud(source_model, config)
    target_down, target_fpfh = preprocess_point_cloud(target_cluster, config)

    ransac = run_global_registration(
        source_down=source_down,
        target_down=target_down,
        source_fpfh=source_fpfh,
        target_fpfh=target_fpfh,
        config=config,
    )

    source_full = o3d.geometry.PointCloud(source_model)
    target_full = o3d.geometry.PointCloud(target_cluster)
    estimate_normals(source_full, config.normal_radius())
    estimate_normals(target_full, config.normal_radius())

    initial_candidates = {
        "ransac": np.asarray(ransac.transformation),
        "tabletop_pca": estimate_tabletop_pca_initial(source_full, target_full),
    }
    icp_results = {
        name: run_point_to_plane_icp(source_full, target_full, transform, config)
        for name, transform in initial_candidates.items()
    }
    icp_initial_name, icp = select_best_icp_result(icp_results)

    estimated_pose_info = {
        "ransac_transformation": np.asarray(ransac.transformation).tolist(),
        "icp_transformation": np.asarray(icp.transformation).tolist(),
        "ransac_fitness": float(ransac.fitness),
        "ransac_inlier_rmse": float(ransac.inlier_rmse),
        "icp_fitness": float(icp.fitness),
        "icp_inlier_rmse": float(icp.inlier_rmse),
        "icp_initial_source": icp_initial_name,
        "icp_candidate_results": {
            name: {
                "fitness": float(result.fitness),
                "inlier_rmse": float(result.inlier_rmse),
                "transformation": np.asarray(result.transformation).tolist(),
            }
            for name, result in icp_results.items()
        },
        "voxel_size": config.voxel_size,
        "thresholds": {
            "normal_radius": config.normal_radius(),
            "fpfh_radius": config.fpfh_radius(),
            "ransac_distance_threshold": config.ransac_distance_threshold(),
            "icp_distance_threshold": config.icp_distance_threshold(),
            "ransac_attempts": config.ransac_attempts,
            "ransac_mutual_filter": False,
        },
        "downsampled_point_counts": {
            "source": len(source_down.points),
            "target": len(target_down.points),
        },
    }

    final_alignment = make_final_alignment_cloud(target_cluster, source_model, np.asarray(icp.transformation))
    write_json(output_dir / "estimated_pose.json", estimated_pose_info)
    write_point_cloud(output_dir / "final_alignment.ply", final_alignment)

    return RegistrationResult(
        ransac_transformation=np.asarray(ransac.transformation),
        icp_transformation=np.asarray(icp.transformation),
        ransac_fitness=float(ransac.fitness),
        ransac_inlier_rmse=float(ransac.inlier_rmse),
        icp_fitness=float(icp.fitness),
        icp_inlier_rmse=float(icp.inlier_rmse),
        estimated_pose_info=estimated_pose_info,
        final_alignment=final_alignment,
    )


def preprocess_point_cloud(
    cloud: o3d.geometry.PointCloud,
    config: PipelineConfig,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    downsampled = cloud.voxel_down_sample(config.voxel_size)
    if len(downsampled.points) < 20:
        raise RuntimeError(
            f"Downsampled point cloud has only {len(downsampled.points)} points. "
            "Try decreasing --voxel-size."
        )

    estimate_normals(downsampled, config.normal_radius())
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        downsampled,
        o3d.geometry.KDTreeSearchParamHybrid(radius=config.fpfh_radius(), max_nn=100),
    )
    return downsampled, fpfh


def estimate_normals(cloud: o3d.geometry.PointCloud, radius: float) -> None:
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )
    cloud.normalize_normals()


def run_point_to_plane_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    initial_transform: np.ndarray,
    config: PipelineConfig,
) -> o3d.pipelines.registration.RegistrationResult:
    return o3d.pipelines.registration.registration_icp(
        source,
        target,
        config.icp_distance_threshold(),
        initial_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80),
    )


def select_best_icp_result(
    results: dict[str, o3d.pipelines.registration.RegistrationResult],
) -> tuple[str, o3d.pipelines.registration.RegistrationResult]:
    best_name, best_result = max(
        results.items(),
        key=lambda item: (float(item[1].fitness), -float(item[1].inlier_rmse)),
    )
    ransac_result = results.get("ransac")
    if ransac_result is not None:
        fitness_gap = float(best_result.fitness) - float(ransac_result.fitness)
        rmse_gap = float(ransac_result.inlier_rmse) - float(best_result.inlier_rmse)
        if fitness_gap <= 0.02 and rmse_gap <= 0.001:
            return "ransac", ransac_result
    return best_name, best_result


def estimate_tabletop_pca_initial(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> np.ndarray:
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)

    source_basis, source_center_xy = oriented_xy_basis(source_points)
    target_basis, target_center_xy = oriented_xy_basis(target_points)

    rotation_xy = target_basis @ source_basis.T
    transform = np.eye(4)
    transform[:2, :2] = rotation_xy

    source_center = np.array([source_center_xy[0], source_center_xy[1], np.min(source_points[:, 2])])
    target_center = np.array([target_center_xy[0], target_center_xy[1], np.min(target_points[:, 2])])
    transform[:3, 3] = target_center - transform[:3, :3] @ source_center
    return transform


def oriented_xy_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = points[:, :2]
    center = xy.mean(axis=0)
    centered = xy - center
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    primary = eigenvectors[:, int(np.argmax(eigenvalues))]

    projections = centered @ primary
    skew = float(np.mean(projections**3))
    if skew < 0.0:
        primary = -primary

    secondary = np.array([-primary[1], primary[0]])
    basis = np.column_stack([primary, secondary])
    if np.linalg.det(basis) < 0.0:
        basis[:, 1] *= -1.0
    return basis, center


def run_global_registration(
    source_down: o3d.geometry.PointCloud,
    target_down: o3d.geometry.PointCloud,
    source_fpfh: o3d.pipelines.registration.Feature,
    target_fpfh: o3d.pipelines.registration.Feature,
    config: PipelineConfig,
) -> o3d.pipelines.registration.RegistrationResult:
    distance_threshold = config.ransac_distance_threshold()
    results = []
    for _ in range(config.ransac_attempts):
        results.append(
            o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                source_down,
                target_down,
                source_fpfh,
                target_fpfh,
                False,
                distance_threshold,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                4,
                [
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
                ],
                o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
            )
        )
    return max(results, key=lambda result: (float(result.fitness), -float(result.inlier_rmse)))
