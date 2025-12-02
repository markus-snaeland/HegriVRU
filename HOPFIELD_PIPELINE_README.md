# Hopfield-SIREN Hybrid Pipeline

A complete demonstration of the **Double-Wave Architecture** using the **Hopfield-SIREN Hybrid** neural hologram.

## Overview

This pipeline integrates:
1.  **Wave Optics (ASM/WDF):** Generates input wave states and samples rays from the Wigner Distribution Function.
2.  **Physics Oracle:** Uses an analytic solver (Snell's Law) to provide ground truth routing data.
3.  **Hopfield-SIREN Hybrid:** A neural architecture that combines:
    *   **SIREN Trunk:** Encodes continuous wave manifolds.
    *   **Hopfield Layer:** Associative memory for handling discontinuities (wormholes, sharp edges).
    *   **SIREN Head:** Decodes latent states back to physical properties.

## Pipeline Steps

```
┌─────────────────────────────────────────────────────────────────┐
│  Step 1: Wave Physics (WDF & ASM)                               │
│  ─────────────────────────────────────────────────────────────  │
│  • Generate 1D Gaussian Wave (Blue, 470nm)                     │
│  • Compute Wigner Distribution Function (Phase Space)          │
│  • Sample discrete rays from WDF energy density                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 2: Oracle Query (Ground Truth)                           │
│  ─────────────────────────────────────────────────────────────  │
│  • Scene: Blue Glass Sphere (IOR=1.5)                          │
│  • Query Analytic Oracle for exact refraction                  │
│  • Get: Direction, Delta Omega, Optical Path Length            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 3: Hopfield-SIREN Training                               │
│  ─────────────────────────────────────────────────────────────  │
│  • Input: 10D (Pos, Dir, Wave, Polarization)                   │
│  • Model: HopfieldRayTransfer3D                                │
│  • Mechanism:                                                  │
│      Input → SIREN Encoder → Latent State                      │
│      Latent State → Hopfield Memory → Retrieved State          │
│      Retrieved State → SIREN Decoder → Output (12D)            │
│  • Loss: Cosine Similarity (Dir) + MSE (Omega)                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 4: Visualization & Analysis                              │
│  ─────────────────────────────────────────────────────────────  │
│  • 3D Ray Tracing: Input vs Oracle vs Hopfield Prediction      │
│  • Attention Map: Visualize active memory patterns             │
└─────────────────────────────────────────────────────────────────┘
```

## Usage

```bash
python train_hopfield_pipeline.py
```

## Outputs

*   `hopfield_wdf_phase_space.png`: Visualization of the input wave's phase space.
*   `hopfield_training_3d_scene.png`: 3D visualization of the ray routing.
*   `hopfield_attention_map.png`: Heatmap showing which Hopfield memory patterns were activated.

## Key Architecture: HopfieldRayTransfer3D

The `HopfieldRayTransfer3D` class (in `src/manifold_engine/distillery/neural_hologram.py`) solves the **Transportation Limitation** of pure SIRENs.

*   **Problem:** Pure SIRENs struggle with discontinuities (e.g., light teleporting or splitting).
*   **Solution:** The Hopfield layer acts as a differentiable router/associative memory. It can "jump" the signal to a learned exit state based on similarity, allowing the network to model discontinuous manifolds (like wormholes or complex refractive boundaries) while maintaining differentiability.
