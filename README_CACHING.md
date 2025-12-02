# Temporal Coherence & Causal Caching
**Feature Added: 2025-11-30**

This module implements the "Light Moves, Caches Listen" architecture, optimizing rendering by caching the neural hologram's output field.

## Theory
The scattering operator $S_k$ depends on the illumination $\ell$, but the *outgoing boundary field* $L_{out}$ it produces is independent of the viewer's position.
-   **Static Light, Moving Camera**: We cache $L_{out}$ on the boundary. Rendering is purely geometric (Green's function propagation) using the cached field. No neural inference is required.
-   **Dynamic Light**: When illumination changes, we identify the "causal footprint" (affected rays) and only re-run the neural network for those specific boundary points.

## Implementation
1.  **`HolographicLightFieldCache`**: A class that stores the exit state (Position, Direction, Phase, Amplitude) of rays leaving the hologram.
2.  **Frame 1 (Full Update)**: The cache is populated by running the `HopfieldRayTransfer3D` model on all source rays.
3.  **Frame 2 (Camera Move)**: The camera moves from $z=3.0$ to $z=4.0$. The pipeline reuses the cached field to propagate light to the new sensor plane. **Zero neural inference is performed.**
4.  **Frame 3 (Light Change)**: We simulate a light shift by perturbing 20% of the input rays. The cache updates *only* those 20% of entries by running the model on the subset. The rest remain valid.

## Usage
The demo runs automatically at the end of the pipeline:
```bash
python train_hopfield_pipeline.py
```

## Output
-   `frame1_viewA.png`: Initial render.
-   `frame2_viewB.png`: Render from new viewpoint (using cache).
-   `frame3_viewB_newlight.png`: Render with updated lighting (partial neural update).
