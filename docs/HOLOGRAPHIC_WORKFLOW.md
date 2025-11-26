# Holographic Distillation Workflow

**Version**: 1.1 (Wigner Update)
**Date**: November 26, 2025
**Concept**: Teacher-Student Distillation via Contribution Manifolds & Wigner Functions

This document details the workflow for creating, training, and deploying **Neural Holograms**.

---

## **1. The Philosophy**

The core idea of HEGRI is that **Truth is expensive**, but **Interpolation is cheap**.

1.  **The Oracle (Teacher)**: Our physics engines (Wave Simulation, ASM Wave Optics, FDTD) are slow but physically exact. They generate the "Ground Truth" for training.
2.  **The Translator (WDF)**: The **Wigner Distribution Function** converts complex wave data into training samples, preserving angular correlations and coherence.
3.  **The Hologram (Student)**: A Neural Network (SIREN) that learns to mimic the Oracle's input/output relationship. It is an **Implicit Neural Representation** of the object's optical properties.

We do not "render" with the Neural Network. We "route" with it. The network acts as a **LUT (Look-Up Table) on steroids**, compressing gigabytes of light field data into kilobyte-sized weights.

---

## **2. The Training Pipeline**

### **Phase 1: Definition**
Select the object to be distilled.
*   **Input**: A `MaterialCompoundPrimitive` (e.g., a complex 3MF diamond model, a lens stack).
*   **Boundaries**: Define the **Bounding Box (AABB)** that encloses the object. This box becomes the "Event Horizon" of the Hologram.

### **Phase 2: Oracle Interrogation (Data Generation)**
We need to map the **Contribution Manifold**: the 4D function mapping incoming rays to outgoing rays.

#### **A. Geometric Objects (Lenses, Crystals)**
*   **Engine**: `OracleScheduler` (Wave Simulation).
*   **Process**:
    1.  Generate wave packets on the surface of the AABB pointing inward.
    2.  Propagate them through the actual geometry using quantum-level physics.
    3.  Record the exit state for training data.

#### **B. Diffractive Objects (Apertures, Gratings)**
*   **Engine**: `AngularSpectrumSolver` (ASM).
*   **Bridge**: `WignerTransformer` (WDF).
*   **Process**:
    1.  **Simulate**: Compute the diffracted complex field $U(x,y)$ at the exit plane using ASM.
    2.  **Transform**: Compute the Wigner Distribution $W(x, k)$ of the output field.
    3.  **Sample**: Use the WDF density to sample millions of training examples $(x, \omega)$.
    *   *Why WDF?*: Unlike simple intensity sampling, WDF preserves the **angular correlations** (coherence) of the field. It correctly captures that light at a specific position is moving in a specific spread of directions.

### **Phase 3: Distillation (Training)**
We train a **SIREN (Sinusoidal Representation Network)** to overfit this data.

*   **Architecture**: `NeuralHologram3D` (5 layers, 256 hidden units).
*   **Input**: 7D Vector $(x, y, z, d_x, d_y, d_z, \lambda)$.
*   **Output**: 4D Vector $(d'_x, d'_y, d'_z, \delta\Omega)$.
*   **Loss Functions**:
    *   **Direction**: Cosine Similarity ($1 - \hat{d} \cdot d_{gt}$).
    *   **Divergence**: MSE ($\delta\Omega - \delta\Omega_{gt})^2$.

---

## **3. Using the Hologram (Runtime)**

Once trained, the `NeuralHologram` replaces the complex geometry in the scene.

### **3.1 Placement Strategy**
1.  **Remove**: Unload the heavy `MaterialCompoundPrimitive` (thousands of triangles).
2.  **Replace**: Insert a `NeuralHologramPrimitive` at the same location.
3.  **Proxy**: The primitive is geometrically a simple **AABB** (or OBB).

### **3.2 The Runtime Loop (Backward Causality)**
At render time, the system operates via **Targeted Rendering** (Backward Tracing):

1.  **Causality Trigger**: A sensor pixel generates a "Demand" for light from a specific direction.
2.  **Hologram Query**: The query ray hits a `NeuralHologramPrimitive`.
3.  **Inverse Routing**:
    *   We query the Hologram with the *outgoing* direction (View Vector).
    *   The Hologram returns the *incoming* direction (Source Vector) and the **Throughput Weight** (Wigner Magnitude).
    *   **Coherent Objects** (Lenses): Return a single deterministic direction.
    *   **Diffuse Objects** (Snowman): Return a probability distribution of directions.
4.  **Connection**: We connect the resulting vector to light sources. The final pixel intensity is `Source * Throughput`.

**See [WIGNER_HOLOGRAPHY_DEEP_DIVE.md](WIGNER_HOLOGRAPHY_DEEP_DIVE.md) for full details.**

**CRITICAL**: Rendering is done ONLY by Neural Holograms. The Oracle is never used at render time.

---

## **4. Scene Hierarchy: "The Second Hologram"**

You asked: *"Do we need a second scene hologram?"*

The answer depends on what you are optimizing.

### **Type A: Object Holograms (The "Props")**
*   **What**: Replacing discrete objects (Statues, Glassware, Lenses).
*   **Use Case**: You have a scene with expensive refractive objects. You distill them individually.
*   **Placement**: Placed explicitly in the scene graph like any other mesh.

### **Type B: Scene Holograms (The "Stage")**
*   **What**: Replacing the entire background or complex environment.
*   **Relation to NeRF**: This is effectively a NeRF or Light Field.
*   **Use Case**: The "Second Hologram" would be the **World Itself**.
    *   Imagine a complex cathedral background. Instead of loading the geometry, you load a `SceneHologram`.
    *   Any ray that misses the foreground objects "hits" the Scene Hologram.
    *   The Scene Hologram returns the radiance $L(\omega)$ coming from infinity (or a bounding sphere).

**Summary**:
*   Start with **Object Holograms** to optimize specific expensive assets.
*   Use a **Scene Hologram** (EnvMap / NeRF) if the background geometry is too heavy.

---

## **5. Example Workflow**

1.  **Ingest**: `lens_assembly.3mf`.
2.  **Train**: Run `python train_hologram.py --target lens_assembly.3mf --rays 10M --use-wigner`.
3.  **Save**: Outputs `lens_assembly.pth` (The Neural Weights).
4.  **Edit Scene**:
    ```python
    # Old
    # scene.add(MaterialCompoundPrimitive("lens_assembly.3mf"))
    
    # New
    scene.add(NeuralHologramPrimitive(
        weights="lens_assembly.pth",
        bounds=AABB((-1,-1,-1), (1,1,1))
    ))
    ```
5.  **Render**: The Neural Hologram handles all wave packets directly. **100x Speedup.** (Oracle is NOT used at render time.)
