<h1 align="center">TerraVision</h1>

<p align="center">CPU-based 3D reconstruction and photo-textured architecture with NumPy and Pillow.</p>

<p align="center">
  <a href="#quick-start"><img src="media/guide.svg" height="38" alt="Quick start"></a>
  <a href="#campus-viewer"><img src="media/viewer.svg" height="38" alt="Viewer"></a>
  <a href="TerraVision.ipynb"><img src="media/colab.svg" height="38" alt="Colab notebook"></a>
</p>

<p align="center">
  <a href="media/campus-tour.mp4"><img src="media/campus-tour.gif" width="100%" alt="IIIT Bhagalpur campus facades rendered on the left. The right panel tracks each virtual camera along its orange path."></a>
</p>

<p align="center"><strong>IIIT Bhagalpur</strong> · Five facade studies · <a href="media/campus-tour.mp4">Watch the MP4</a></p>

## Campus viewer

The left panel shows the rendered camera view. On the right, the green camera moves along the orange path. The tour visits the academic block, glass building, hostel entrance, boys’ hostel and tower in sequence.

These models use hand-marked corners and estimated depths from photographs. Each facade has its own coordinate system. The sweep illustrates camera motion, and the distances between buildings are unknown. See the [photo sources](campus/sources.json) and [model notes](campus/README.md).

Open [campus/viewer.html](campus/viewer.html) locally in a browser and drag to rotate. To regenerate the models, viewer and split-screen preview, install the [Python dependencies](requirements.txt) and run the following from the repository root. The last command also needs FFmpeg on your PATH.

```bash
python vision.py campus
python campus_viewer.py
python build_preview.py
```

## Voxel reconstruction

![Held-out camera sweep](result/preview.gif)

TerraVision also learns voxel colours and opacity from calibrated images. This separate demo runs offline after installation and needs no GPU.

## Quick start

    python -m pip install -r requirements.txt
    python vision.py demo --size 104 --steps 1800
    python -m unittest discover -v

The demo generates a toy mushroom from ellipsoids and writes RGB images plus known camera poses. Only the 48 training photographs and their poses go into reconstruction. The renderer reloads the saved grid, predicts 18 other views and compares them to synthetic references. The measured mean full-frame RGB PSNR was 21.83 dB, including the white background.

Outputs in tv-result include model.npz, a coloured surface point cloud (surface.ply), preview.gif, three pairs of reference and predicted images, and metrics.json. The result folder holds an example run. To reproduce the included preview without fitting again, run the following from the extracted project.

    python vision.py render --scene result/sample --out result

### Use a calibrated dataset

    python vision.py train --scene photos --out my-model --size 80 --steps 1200
    python vision.py render --scene photos --out my-model

Use transforms_train.json for training and transforms_val.json for evaluation. See result/sample for complete examples. Each file needs camera_angle_x (horizontal radians) and a frames array. Each frame needs file_path and a 4 by 4 transform_matrix mapping camera coordinates to world coordinates. The camera looks along local negative Z with positive Y up. Use square pixels, centred principal point and a fixed image size for evaluation. Place the entire object inside the cube [-1,1] on each axis, in view of every camera. Use a white or transparent background. Camera calibration and foreground segmentation for arbitrary scenes are outside this version.

## How it works

1. Project each voxel centre into all training silhouettes and intersect their masks.
2. Sample camera rays in depth order, retaining up to 24 occupied samples per ray.
3. Initialise colour from observed pixels. Fit RGB and opacity by projected stochastic gradient descent, using the analytic derivative of front-to-back alpha compositing over white.
4. Render new views from the saved grid. Export boundary voxels as a point cloud.

This is an explicit, view-independent voxel model. Voxel resolution limits fine details, and silhouettes cannot uniquely recover hidden concavities. The point cloud represents the carved boundary, not a watertight mesh.
