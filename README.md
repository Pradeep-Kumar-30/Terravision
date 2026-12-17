# TerraVision | CPU reconstruction

![Held-out camera sweep](result/preview.gif)

TerraVision reconstructs a coloured voxel grid from calibrated photographs. The standalone implementation uses NumPy for array operations and Pillow for image I/O. No neural framework, external model, GPU, or internet connection is required after installation.

## Run from this directory

    python -m pip install -r requirements.txt
    python vision.py demo --size 104 --steps 1800
    python -m unittest discover -v

The demo generates a toy mushroom from ellipsoids and writes RGB images plus known camera poses. Only the 48 training photographs and their poses go into reconstruction. The renderer reloads the saved grid, predicts 18 other views and compares them to synthetic references. The measured mean full-frame RGB PSNR was 21.83 dB, including the white background.

Outputs in tv-result include model.npz, a coloured surface point cloud (surface.ply), preview.gif, three pairs of reference and predicted images, and metrics.json. The result folder holds an example run. To reproduce the included preview without fitting again, run the following from the extracted project.

    python vision.py render --scene result/sample --out result

## Use a calibrated dataset

    python vision.py train --scene photos --out my-model --size 80 --steps 1200
    python vision.py render --scene photos --out my-model

Use transforms_train.json for training and transforms_val.json for evaluation. See result/sample for complete examples. Each file needs camera_angle_x (horizontal radians) and a frames array. Each frame needs file_path and a 4 by 4 transform_matrix mapping camera coordinates to world coordinates. The camera looks along local negative Z with positive Y up. Use square pixels, centred principal point and a fixed image size for evaluation. Place the entire object inside the cube [-1,1] on each axis, in view of every camera. Use a white or transparent background. Camera calibration and foreground segmentation for arbitrary scenes are outside this version.

## How it works

1. Project each voxel centre into all training silhouettes and intersect their masks.
2. Sample camera rays in depth order, retaining up to 24 occupied samples per ray.
3. Initialise colour from observed pixels. Fit RGB and opacity by projected stochastic gradient descent, using the analytic derivative of front-to-back alpha compositing over white.
4. Render new views from the saved grid. Export boundary voxels as a point cloud.

This is an explicit, view-independent voxel model. Voxel resolution limits fine details, and silhouettes cannot uniquely recover hidden concavities. The point cloud represents the carved boundary, not a watertight mesh.
