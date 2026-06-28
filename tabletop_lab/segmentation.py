from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

from tabletop_lab.config import PipelineConfig
from tabletop_lab.io_utils import write_json, write_point_cloud
from tabletop_lab.visualization import color_clusters


@dataclass(frozen=True)
class PlaneRemovalResult:
    scene_no_table: o3d.geometry.PointCloud
    table_cloud: o3d.geometry.PointCloud
    table_info: dict


@dataclass(frozen=True)
class ClusteringResult:
    clusters_cloud: o3d.geometry.PointCloud
    target_cluster: o3d.geometry.PointCloud
    labels: np.ndarray
    clusters_info: dict
    selected_cluster_id: int


def remove_table_plane(
    scene_raw: o3d.geometry.PointCloud,
    config: PipelineConfig,
    output_dir: Path,
) -> PlaneRemovalResult:
    plane_model, inliers = scene_raw.segment_plane(
        distance_threshold=config.plane_distance_threshold,
        ransac_n=config.plane_ransac_n,
        num_iterations=config.plane_num_iterations,
    )

    table_cloud = scene_raw.select_by_index(inliers)
    scene_no_table = scene_raw.select_by_index(inliers, invert=True)

    normal = np.asarray(plane_model[:3], dtype=float)
    normal_norm = float(np.linalg.norm(normal))
    unit_normal = normal / normal_norm if normal_norm > 0.0 else normal
    roughly_vertical = bool(abs(float(unit_normal[2])) > 0.9)

    table_info = {
        "plane_coefficients": list(map(float, plane_model)),
        "raw_scene_point_count": len(scene_raw.points),
        "table_inlier_count": len(inliers),
        "remaining_point_count": len(scene_no_table.points),
        "unit_normal": unit_normal.tolist(),
        "normal_roughly_vertical": roughly_vertical,
        "distance_threshold": config.plane_distance_threshold,
        "ransac_n": config.plane_ransac_n,
        "num_iterations": config.plane_num_iterations,
    }

    write_point_cloud(output_dir / "scene_no_table.ply", scene_no_table)
    write_json(output_dir / "table_plane.json", table_info)
    return PlaneRemovalResult(scene_no_table, table_cloud, table_info)


def cluster_objects(
    scene_no_table: o3d.geometry.PointCloud,
    main_object_center: np.ndarray,
    config: PipelineConfig,
    output_dir: Path,
) -> ClusteringResult:
    if scene_no_table.is_empty():
        raise ValueError("Cannot cluster objects because scene_no_table is empty.")

    labels = np.asarray(
        scene_no_table.cluster_dbscan(
            eps=config.dbscan_eps,
            min_points=config.dbscan_min_points,
            print_progress=False,
        )
    )

    valid_labels = sorted(int(label) for label in np.unique(labels) if label >= 0)
    if not valid_labels:
        raise RuntimeError(
            "DBSCAN found no object clusters. Try increasing --dbscan-eps or lowering --dbscan-min-points."
        )

    points = np.asarray(scene_no_table.points)
    cluster_summaries: list[dict] = []
    best_cluster_id = -1
    best_distance = float("inf")

    selectable_labels: list[int] = []
    for label in valid_labels:
        cluster_indices = np.flatnonzero(labels == label)
        cluster_points = points[cluster_indices]
        centroid = cluster_points.mean(axis=0)
        centroid_distance = float(np.linalg.norm(centroid - main_object_center))
        cluster_cloud = scene_no_table.select_by_index(cluster_indices.tolist())
        aabb = cluster_cloud.get_axis_aligned_bounding_box()

        try:
            obb = cluster_cloud.get_oriented_bounding_box()
            obb_extent = obb.extent.tolist()
        except RuntimeError:
            obb_extent = None

        cluster_summaries.append(
            {
                "cluster_id": label,
                "point_count": int(len(cluster_indices)),
                "centroid": centroid.tolist(),
                "aabb_extent": aabb.get_extent().tolist(),
                "obb_extent": obb_extent,
                "distance_to_main_object_center": centroid_distance,
            }
        )

        if len(cluster_indices) >= config.min_cluster_points:
            selectable_labels.append(label)

        if len(cluster_indices) >= config.min_cluster_points and centroid_distance < best_distance:
            best_distance = centroid_distance
            best_cluster_id = label

    if best_cluster_id < 0:
        raise RuntimeError(
            "DBSCAN clusters were found, but all were below --min-cluster-points. "
            "Try lowering --min-cluster-points."
        )

    selected_indices = np.flatnonzero(labels == best_cluster_id)
    target_cluster = scene_no_table.select_by_index(selected_indices.tolist())
    selected_centroid = np.asarray(target_cluster.points).mean(axis=0)

    clusters_info = {
        "dbscan_eps": config.dbscan_eps,
        "dbscan_min_points": config.dbscan_min_points,
        "cluster_count": len(valid_labels),
        "selectable_cluster_count": len(selectable_labels),
        "min_cluster_points": config.min_cluster_points,
        "clusters": cluster_summaries,
        "selected_cluster_id": int(best_cluster_id),
        "selected_cluster_centroid": selected_centroid.tolist(),
        "ground_truth_main_object_center": main_object_center.tolist(),
        "selected_centroid_distance": best_distance,
        "noise_point_count": int(np.count_nonzero(labels < 0)),
    }

    clusters_cloud = color_clusters(scene_no_table, labels)
    write_point_cloud(output_dir / "clusters.ply", clusters_cloud)
    write_point_cloud(output_dir / "target_cluster.ply", target_cluster)
    write_json(output_dir / "clusters.json", clusters_info)

    return ClusteringResult(
        clusters_cloud=clusters_cloud,
        target_cluster=target_cluster,
        labels=labels,
        clusters_info=clusters_info,
        selected_cluster_id=int(best_cluster_id),
    )
