# open3d-tabletop-pose-lab

A small, reproducible Open3D perception lab for tabletop object pose estimation.

The project generates its own synthetic tabletop point cloud, removes the table plane,
clusters tabletop objects, registers a known asymmetric object model to the observed
target cluster, and reports quantitative pose error against synthetic ground truth.

No external dataset is required.

## Why Synthetic Data

Synthetic geometry keeps the demo self-contained and repeatable. Each run knows the
ground-truth pose of the target object, which makes it possible to report real pose
errors instead of only showing qualitative visualizations.

This is useful for interviews because the project demonstrates a complete perception
pipeline:

1. scene generation
2. geometric segmentation
3. object clustering
4. feature-based global registration
5. ICP refinement
6. metric-based evaluation

## Install

Use the dedicated conda environment verified for this project:

```bash
conda create -n open3d_lab python=3.11 -y
conda activate open3d_lab
python -m pip install -r requirements.txt
```

## Run

```bash
python -m tabletop_lab.run_pipeline --seed 0
```

Useful options:

```bash
python -m tabletop_lab.run_pipeline --seed 0 --output-dir outputs/demo_seed_0
python -m tabletop_lab.run_pipeline --noise-std 0.002
python -m tabletop_lab.run_pipeline --voxel-size 0.02
python -m tabletop_lab.run_pipeline --num-distractors 2
```

## Quick Check

```bash
python -m tabletop_lab.run_pipeline --seed 0
cat outputs/metrics.json
cat outputs/estimated_pose.json
```

## Pipeline Overview

The CLI runs these stages:

1. Generate a rectangular table, one asymmetric target object, and distractor objects.
2. Save the clean target source model and synthetic ground-truth pose.
3. Segment the table using RANSAC plane segmentation.
4. Cluster non-table points with DBSCAN.
5. Select the target cluster by nearest centroid to the known target center.
6. Register the clean target model to the observed target cluster using FPFH and RANSAC.
7. Refine the result with point-to-plane ICP.
8. Compare the estimated pose to ground truth.
9. Save point clouds and JSON metrics.

For stability on this compact synthetic scene, FPFH/RANSAC is run a few times and the
best fitness/RMSE result is used. ICP is also evaluated from a simple upright tabletop
PCA transform as a fallback. The final estimate keeps the candidate with better Open3D
ICP fitness/RMSE, and all candidate results are saved.

## Key Open3D Methods Used

- `voxel_down_sample`
- `estimate_normals`
- `segment_plane`
- `cluster_dbscan`
- `compute_fpfh_feature`
- `registration_ransac_based_on_feature_matching`
- `registration_icp` with point-to-plane estimation

## Outputs

By default outputs are written to `outputs/`.

Important files:

```text
outputs/object_model.ply
outputs/target_object_observed.ply
outputs/scene_raw.ply
outputs/scene_no_table.ply
outputs/clusters.ply
outputs/target_cluster.ply
outputs/final_alignment.ply

outputs/ground_truth.json
outputs/table_plane.json
outputs/clusters.json
outputs/estimated_pose.json
outputs/metrics.json
```

Inspect these first:

- `metrics.json`: final translation and rotation error
- `estimated_pose.json`: RANSAC and ICP fitness/RMSE
- `final_alignment.ply`: target cluster and aligned source model in different colors
- `clusters.ply`: DBSCAN clusters after table removal

## Inspect Point Clouds

Use the lightweight viewer script after running the pipeline:

```bash
python scripts/view_outputs.py --file outputs/scene_raw.ply
python scripts/view_outputs.py --file outputs/clusters.ply
python scripts/view_outputs.py --file outputs/target_cluster.ply
python scripts/view_outputs.py --file outputs/final_alignment.ply
```

## Metrics

`translation_error_m` is the Euclidean distance between the estimated and ground-truth
target translation.

`rotation_error_deg` is the angular difference between the estimated and ground-truth
rotation matrices.

Because the scene is synthetic, these metrics are available without external labels.

## Limitations

- This project is a compact synthetic Open3D geometry pipeline demo, not a
  production-ready real-world 6D pose estimation system.
- The scene is geometric and synthetic, not photorealistic.
- FPFH + RANSAC can be sensitive to voxel size, object symmetry, and object scale.
- DBSCAN parameters are tuned for the default tabletop dimensions.
- The target cluster is selected using known ground-truth center for demonstration.
- PNG screenshots are intentionally not required; `.ply` and `.json` outputs are the
  stable artifacts.

## Future Work

- Add a lightweight Streamlit dashboard that displays saved outputs.
- Add multiple target object variants and aggregate metrics across seeds.
- Add optional camera viewpoint cropping or partial object observations.
- Add screenshot export when Open3D offscreen rendering is available.
