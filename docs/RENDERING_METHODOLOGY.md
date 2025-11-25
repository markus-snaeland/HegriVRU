# Rendering Methodology

**Version**: 2.1 (The Wave Optics Update)
**Date**: November 25, 2025
**Paradigm**: Analytic Wave Optics / Exact Physics

This document outlines the concrete pipeline for rendering an image using the HEGRI Pure Physics Oracle.
It follows the "Ingest -> Transmute -> Schedule -> Sense" flow established in Version 2.0, upgraded to support **Pure Analytic Integration**.

---

## **Stage 1: The Alchemical Layer (Preparation)**

Before any physics can run, the scene must be prepared. This is the **Alchemical Layer**.

### **1.1 The Bench Experiment**
A simulation is defined by a `BenchExperiment`. This is the "Recipe".
*   **Geometry**: A list of source files (3MF, STL, STEP).
*   **Materials**: Mapping of source material IDs to `MaterialProfile` objects defining spectral refractive index $\tilde{n}(\lambda)$ and absorption.
*   **Light Sources**: Configuration of the emitter (Point, Planar, Laser).
*   **Detectors**: Configuration of the `RetinalSensor` (Resolution, Physical Size, Position).

### **1.2 Ingestion & Transmutation**
Raw meshes ("Lead") are not suitable for optical routing. They must be transmuted into "Gold".
1.  **Load**: `ThreeMFImporter` reads the raw geometry.
2.  **Decompose**: `decompose_to_convex` breaks complex concave shapes into convex sub-volumes (V-HACD).
3.  **Compound**: `MaterialCompoundPrimitive` wraps these parts, identifying shared faces as "virtual boundaries" to allow seamless internal transmission.
4.  **Result**: A `Manifold` (a list of `IPrimitiveAnchor` objects) ready for the Oracle.

---

## **Stage 2: The Oracle Layer (Scheduling)**

The **OracleScheduler** is the heart of the engine. It simulates the flow of time, energy, and phase.

### **2.1 Wave Packet Generation**
The Light Source generates a burst of `WavePacket3D`s.
*   Each packet carries: Origin, Direction, Wavelengths, Amplitude, Phase, and **Solid Angle** ($\Omega$).
*   The packet represents a Gaussian Beam with divergence defined by $\Omega$.

### **2.2 The Propagation Loop**
For each active wave packet, the Oracle performs the following cycle until termination:
1.  **Intersection Test**: Find the nearest primitive in the Manifold along the ray. (Accelerated by **BVH**).
2.  **Routing**: Call `primitive.query_manifold(packet)`.
    *   Computes exact entry/exit points.
    *   Computes surface normal and `delta_omega` (geometric divergence).
    *   Computes `hit_mask` (did we actually hit?).
    *   **Diffraction**: If hitting a `DiffractionEdgePrimitive`, the packet spreads/splits according to Heisenberg Uncertainty.
3.  **Update State**:
    *   Move packet to intersection point.
    *   **Phase Evolution**: $d\phi = k \cdot n \cdot d$. Rigorous accumulation of Optical Path Length.
    *   **Attenuate**: Apply absorption based on medium $\kappa$.
    *   **Refract/Reflect**: Primitive returns new direction (Snell's Law / Fresnel).
4.  **Termination Check**:
    *   **Absorption**: Is amplitude below threshold?
    *   **Escape**: Is packet outside scene bounds?
    *   **Detection**: Did packet hit a Sensor?

---

## **Stage 3: The Physical Layer (Measurement)**

We do not "render pixels". We "measure flux".

### **3.1 Retinal Sensor**
The `RetinalSensor` replaces the discrete `PlanarDetector`.
*   It is a collection of `Photoreceptor` primitives (pixels/cones).
*   It has spectral sensitivity curves (CIE X, Y, Z).

### **3.2 Analytic Integration**
When the Oracle hands a terminated packet to the Sensor:
1.  **Projection**: The Gaussian Beam is projected onto the sensor plane.
2.  **Integration**: The energy absorbed by a pixel is the **Analytic Integral** of the Gaussian PDF over the pixel's rectangular aperture (computed via Error Function `erf`).
3.  **Purity**: This process involves **No Discretization**. Moving a ray by $\epsilon$ smoothly changes the integrated energy. Gradients are fully preserved.
4.  **Interference**: Complex Amplitudes (Phasors) are summed, preserving phase information. $I = |\sum \psi_i|^2$.

---

## **Summary of Data Flow**

```
[BenchExperiment] 
       |
       v
   (Alchemy) -> [Manifold]
       |
       v
    [Oracle] <-> [WavePackets (Phase/Amp/Omega)]
       |
       v
 [RetinalSensor] -> [Analytic Integration] -> [Image]
```
