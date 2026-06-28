from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    output_dir: Path = Path("outputs")
    noise_std: float = 0.002
    voxel_size: float = 0.02
    num_distractors: int = 2

    table_size: tuple[float, float, float] = (1.2, 0.8, 0.04)
    table_top_z: float = 0.0
    table_points: int = 9000
    object_points: int = 3500
    distractor_points: int = 1800

    plane_distance_threshold: float = 0.01
    plane_ransac_n: int = 3
    plane_num_iterations: int = 1000

    dbscan_eps: float = 0.055
    dbscan_min_points: int = 25
    min_cluster_points: int = 200

    ransac_distance_multiplier: float = 1.5
    icp_distance_multiplier: float = 0.6
    ransac_attempts: int = 5

    def normal_radius(self) -> float:
        return self.voxel_size * 2.0

    def fpfh_radius(self) -> float:
        return self.voxel_size * 5.0

    def ransac_distance_threshold(self) -> float:
        return self.voxel_size * self.ransac_distance_multiplier

    def icp_distance_threshold(self) -> float:
        return self.voxel_size * self.icp_distance_multiplier
