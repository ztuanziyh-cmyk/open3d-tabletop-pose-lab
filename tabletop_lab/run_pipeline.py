from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tabletop_lab.config import PipelineConfig
from tabletop_lab.io_utils import ensure_output_dir, write_json
from tabletop_lab.metrics import pose_errors
from tabletop_lab.registration import register_model_to_target
from tabletop_lab.segmentation import cluster_objects, remove_table_plane
from tabletop_lab.synthetic import generate_synthetic_scene, save_synthetic_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a synthetic Open3D tabletop object pose estimation pipeline."
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated artifacts.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.002,
        help="Gaussian noise standard deviation for object points, in meters.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.02,
        help="Voxel size used for registration preprocessing, in meters.",
    )
    parser.add_argument(
        "--num-distractors",
        type=int,
        default=2,
        help="Number of synthetic distractor objects to place on the table.",
    )
    parser.add_argument(
        "--dbscan-eps",
        type=float,
        default=0.055,
        help="DBSCAN neighborhood radius for object clustering, in meters.",
    )
    parser.add_argument(
        "--dbscan-min-points",
        type=int,
        default=25,
        help="DBSCAN minimum points per cluster.",
    )
    parser.add_argument(
        "--min-cluster-points",
        type=int,
        default=200,
        help="Ignore smaller DBSCAN clusters when selecting the target.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        seed=args.seed,
        output_dir=args.output_dir,
        noise_std=args.noise_std,
        voxel_size=args.voxel_size,
        num_distractors=args.num_distractors,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_points=args.dbscan_min_points,
        min_cluster_points=args.min_cluster_points,
    )
    run_pipeline(config)


def run_pipeline(config: PipelineConfig) -> None:
    output_dir = ensure_output_dir(config.output_dir)

    print("Open3D Tabletop Pose Lab")
    print(f"Output directory: {output_dir}")
    print(f"Seed: {config.seed}")
    print(f"Noise std: {config.noise_std:.4f} m")
    print(f"Voxel size: {config.voxel_size:.4f} m")
    print(f"Distractors: {config.num_distractors}")
    print()

    print("[1/6] Generating synthetic scene...")
    synthetic = generate_synthetic_scene(config)
    save_synthetic_outputs(synthetic, output_dir)
    ground_truth_pose = np.asarray(synthetic.ground_truth["main_object_pose_4x4"], dtype=float)
    main_object_center = np.asarray(synthetic.ground_truth["main_object_center"], dtype=float)
    print(f"  raw scene points: {len(synthetic.scene_raw.points)}")
    print(f"  target model points: {len(synthetic.object_model.points)}")
    print(f"  target observed points: {len(synthetic.target_object_observed.points)}")
    print()

    print("[2/6] Removing table plane with RANSAC...")
    plane_result = remove_table_plane(synthetic.scene_raw, config, output_dir)
    table_info = plane_result.table_info
    print(f"  raw scene point count: {table_info['raw_scene_point_count']}")
    print(f"  table inlier count: {table_info['table_inlier_count']}")
    print(f"  remaining point count: {table_info['remaining_point_count']}")
    print(f"  plane coefficients: {format_vector(table_info['plane_coefficients'])}")
    print(f"  normal roughly vertical: {table_info['normal_roughly_vertical']}")
    print()

    print("[3/6] Clustering tabletop objects with DBSCAN...")
    clustering = cluster_objects(plane_result.scene_no_table, main_object_center, config, output_dir)
    clusters_info = clustering.clusters_info
    for cluster in clusters_info["clusters"]:
        print(
            "  cluster "
            f"{cluster['cluster_id']}: points={cluster['point_count']}, "
            f"centroid={format_vector(cluster['centroid'])}, "
            f"aabb_extent={format_vector(cluster['aabb_extent'])}"
        )
    print(f"  selected cluster id: {clusters_info['selected_cluster_id']}")
    print(f"  selected centroid: {format_vector(clusters_info['selected_cluster_centroid'])}")
    print(f"  ground-truth center: {format_vector(clusters_info['ground_truth_main_object_center'])}")
    print(f"  centroid distance: {clusters_info['selected_centroid_distance']:.4f} m")
    print()

    print("[4/6] Registering model with FPFH + RANSAC, then point-to-plane ICP...")
    registration = register_model_to_target(
        synthetic.object_model,
        clustering.target_cluster,
        config,
        output_dir,
    )
    print(f"  RANSAC fitness: {registration.ransac_fitness:.4f}")
    print(f"  RANSAC inlier RMSE: {registration.ransac_inlier_rmse:.5f} m")
    print(f"  ICP initial source: {registration.estimated_pose_info['icp_initial_source']}")
    print(f"  ICP fitness: {registration.icp_fitness:.4f}")
    print(f"  ICP inlier RMSE: {registration.icp_inlier_rmse:.5f} m")
    print()

    print("[5/6] Evaluating pose error...")
    errors = pose_errors(registration.icp_transformation, ground_truth_pose)
    metrics = {
        **errors,
        "ransac_fitness": registration.ransac_fitness,
        "ransac_inlier_rmse": registration.ransac_inlier_rmse,
        "icp_fitness": registration.icp_fitness,
        "icp_inlier_rmse": registration.icp_inlier_rmse,
        "seed": config.seed,
        "noise_std": config.noise_std,
        "voxel_size": config.voxel_size,
    }
    write_json(output_dir / "metrics.json", metrics)
    print(f"  translation error: {errors['translation_error_m']:.4f} m")
    print(f"  rotation error: {errors['rotation_error_deg']:.2f} deg")
    print()

    print("[6/6] Saved artifacts")
    print(f"  {output_dir / 'scene_raw.ply'}")
    print(f"  {output_dir / 'scene_no_table.ply'}")
    print(f"  {output_dir / 'clusters.ply'}")
    print(f"  {output_dir / 'target_cluster.ply'}")
    print(f"  {output_dir / 'final_alignment.ply'}")
    print(f"  {output_dir / 'metrics.json'}")


def format_vector(values: list[float] | tuple[float, ...], precision: int = 4) -> str:
    return "[" + ", ".join(f"{float(value):.{precision}f}" for value in values) + "]"


if __name__ == "__main__":
    main()
