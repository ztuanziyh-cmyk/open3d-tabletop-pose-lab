from __future__ import annotations

import numpy as np
import open3d as o3d


CLUSTER_PALETTE = np.array(
    [
        [0.90, 0.10, 0.12],
        [0.12, 0.47, 0.71],
        [0.17, 0.63, 0.17],
        [1.00, 0.50, 0.05],
        [0.58, 0.40, 0.74],
        [0.55, 0.34, 0.29],
        [0.89, 0.47, 0.76],
        [0.50, 0.50, 0.50],
        [0.74, 0.74, 0.13],
        [0.09, 0.75, 0.81],
    ]
)


def color_clusters(cloud: o3d.geometry.PointCloud, labels: np.ndarray) -> o3d.geometry.PointCloud:
    colored = o3d.geometry.PointCloud(cloud)
    colors = np.zeros((len(labels), 3), dtype=float)
    for i, label in enumerate(labels):
        if label < 0:
            colors[i] = [0.35, 0.35, 0.35]
        else:
            colors[i] = CLUSTER_PALETTE[int(label) % len(CLUSTER_PALETTE)]
    colored.colors = o3d.utility.Vector3dVector(colors)
    return colored


def make_final_alignment_cloud(
    target_cluster: o3d.geometry.PointCloud,
    source_model: o3d.geometry.PointCloud,
    transformation: np.ndarray,
) -> o3d.geometry.PointCloud:
    target = o3d.geometry.PointCloud(target_cluster)
    source = o3d.geometry.PointCloud(source_model)
    target.paint_uniform_color([0.10, 0.45, 0.95])
    source.paint_uniform_color([1.00, 0.45, 0.05])
    source.transform(transformation)
    return target + source
