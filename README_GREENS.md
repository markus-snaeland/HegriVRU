# Green's Function Propagation
**Feature Added: 2025-11-30**

This module validates the neural hologram by propagating the predicted field to a sensor plane using classical electromagnetics (Green's Functions).

## Theory
The neural network predicts the exit state of light rays on the boundary surface $\partial\Omega$. We treat this exit field as a surface current distribution $J(x)$. The electric field at any point $r$ in free space is given by the convolution of $J$ with the free-space Green's function:

$$ E(r) = \int_{\partial\Omega} J(r') \frac{e^{ik|r-r'|}}{4\pi|r-r'|} dS(r') $$

## Implementation
1.  **Source Generation**: We sample 10,000 rays from the trained `HopfieldRayTransfer3D` model. The model predicts their exit position, amplitude, and optical path length (phase).
2.  **Sensor Plane**: We define a virtual sensor plane at $z=3.0$ (downstream from the hologram).
3.  **Propagation**: We compute the discrete sum of contributions from all source points to all sensor pixels.
    *   $J_j = A_j e^{i k \cdot OPL_j}$
    *   $E_i = \sum_j J_j \frac{e^{ik R_{ij}}}{4\pi R_{ij}}$

## Usage
The propagation is automatically run at the end of the pipeline:
```bash
python train_hopfield_pipeline.py
```

## Output
-   **File**: `hologram_greens_propagation.png`
-   **Visualization**: Shows the intensity pattern of the light field after propagating through free space. If the hologram acts as a lens (blue glass sphere), you should see a focusing effect or diffraction pattern.
-   **Demo Script**: `greens_demo.py` provides a standalone validation with synthetic data.
