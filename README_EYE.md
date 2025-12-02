# Holographic Eye Scanner
**Feature Added: 2025-11-24**

The "Holographic Eye" is a virtual camera system that allows us to "see" the trained Neural Hologram.

## How it Works
1.  **Virtual Camera**: We instantiate a `Camera` object at `(0, 0, -3)` looking at the origin.
2.  **Ray Generation**: The camera generates 262,144 rays (512x512 resolution) corresponding to pixel locations.
3.  **Neural Query**: We feed these rays into the trained `HopfieldRayTransfer3D` model.
4.  **Refraction Prediction**: The model predicts the *exit direction* of each ray after passing through the hologram.
5.  **Environment Mapping**:
    - If the ray direction changes (Refraction), we color the pixel based on the new direction (Normal Map style).
    - If the ray direction is unchanged (Miss), we color it black.

## Usage
The scanner is automatically run at the end of the pipeline:
```bash
python train_hopfield_pipeline.py
```

## Output
- **File**: `hologram_eye_scan.png`
- **Visualization**: Shows the refractive sphere against a black background. The colors represent the direction the light is traveling after leaving the sphere.
