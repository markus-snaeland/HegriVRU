# Detailed Stack Specifications and Case Studies

**Version**: 2.2 (Wave Optics & ASM)
**Date**: November 26, 2025
**Status**: Living Document

This document provides comprehensive specifications for each layer of the HEGRI Pure Physics Oracle and detailed case studies demonstrating the end-to-end workflow.

---

## **Part I: Full Stack Specifications**

### **1. The Alchemical Layer (Preparation & Transmutation)**

**Purpose**: To ingest raw geometric data ("Lead") and transmute it into optically routable primitives ("Gold") without losing physical fidelity.

#### **1.1 Component: `ThreeMFImporter`**
*   **Role**: Primary ingestion engine for 3MF archives.
*   **Location**: `src/alchemy/ingestion.py`
*   **Dependencies**: `trimesh`, `lxml`, `networkx`
*   **Process**:
    1.  **Scene Graph Parsing**: Extracts individual mesh objects and their transforms from the 3MF XML structure.
    2.  **Material Binding**: Maps 3MF metadata (color, name) to a `MaterialProfile` from the internal library.
    3.  **Decomposition Trigger**: Passes each non-convex mesh to the Transmutation engine.

#### **1.2 Component: Transmutation Engine**
*   **Role**: Convex decomposition and topology analysis.
*   **Location**: `src/alchemy/transmutation.py`
*   **Algorithm**: V-HACD (Volumetric Hierarchical Approximate Convex Decomposition).
*   **Output**: A list of convex hulls approximating the original shape.
*   **Adjacency Analysis**:
    *   Computes a graph where nodes are convex parts.
    *   Edges represent shared faces (coplanar, opposite normals, overlapping).
    *   **Critical Output**: The `connection_map` used by `MaterialCompoundPrimitive` to "teleport" rays across virtual internal boundaries.

#### **1.3 Component: Material System**
*   **Role**: Definition of physical matter properties.
*   **Location**: `src/alchemy/materials.py`
*   **Data Structure**: `MaterialProfile`
    *   **Complex IOR**: $\tilde{n}(\lambda) = n(\lambda) + i\kappa(\lambda)$ via `SpectralCurve`.
    *   **Dispersion**: Supports analytic curves (Cauchy/Sellmeier) for wavelength-dependent refraction.
    *   **Absorption**: $\kappa$ component drives Beer-Lambert attenuation.

---

### **2. The Oracle Layer (Propagation & Scheduling)**

**Purpose**: To enforce the laws of physics (Conservation of Energy, Least Action) via the time-evolution of Wave Packets.

#### **2.1 Component: `OracleScheduler`**
*   **Role**: The main render loop.
*   **Location**: `src/manifold_engine/oracle.py`
*   **State Machine**:
    *   **Input**: A batch of active `WavePacket3D`.
    *   **Loop**: Iterate until max bounces or energy extinction.
    *   **Logic**:
        1.  **Query**: Ask the `Manifold` for the next intersection (`t`, `normal`, `material`).
        2.  **Evolve Phase**: $d\phi = k \cdot n \cdot d$. Accumulate Optical Path Length (OPL).
        3.  **Update State**: Move packet to intersection point.
        4.  **Attenuate**: Apply absorption based on path length and medium $\kappa$.
        5.  **Refract/Reflect**: Primitive returns new direction (Snell's Law).
        6.  **Cull**: Drop packets below `energy_threshold`.

#### **2.2 Component: `WavePacket3D`**
*   **Role**: The quantum particle-wave duality container.
*   **Location**: `src/manifold_engine/core/data_structures.py`
*   **Properties**:
    *   `origins`: $[N, 3]$ Position vectors.
    *   `directions`: $[N, 3]$ Unit momentum vectors.
    *   `amplitude`: $[N, K]$ Spectral complex amplitude magnitude.
    *   `phase`: $[N, 1]$ or $[N, K]$ Wave phase accumulator.
    *   `spread_omega`: $[N, 1]$ Solid angle divergence (sampling density).

---

### **3. The Physical Layer (Measurement & Detection)**

**Purpose**: To act as the Observer, collapsing the wave function into a measurable signal via analytic integration.

#### **3.1 Component: `RetinalSensor`**
*   **Role**: A physical detector composed of an array of Photoreceptors. Replaces `PlanarDetector`.
*   **Location**: `src/primitives/retinal_sensor.py`
*   **Modes**:
    *   **Intensity**: Incoherent sum of energy ($ \sum |A|^2 $).
    *   **Interference**: Coherent sum of phasors ($ |\sum A e^{i\phi}|^2 $).
*   **Purity**:
    *   Uses **Analytic Integration** (CDF of Gaussian) to compute exact flux coupling between the Wave Packet (Gaussian Beam) and the pixel aperture.
    *   **No Binning/Aliasing**: The calculation is continuous and differentiable w.r.t. geometry.

#### **3.2 Component: `Photoreceptor`**
*   **Role**: A single sensing element (Pixel/Cone).
*   **Location**: `src/primitives/photoreceptor.py`
*   **Physics**:
    *   Integrates incident probability flux over its rectangular area.
    *   Applies `SpectralCurve` sensitivity (CIE X, Y, Z).

---

### **4. The Wave Optics Layer (Diffraction & Holography)**

**Purpose**: To generate ground-truth training data for wave effects and handle exact planar propagation where ray optics fail.

#### **4.1 Component: `AngularSpectrumSolver`**
*   **Role**: Rigorous scalar wave propagator for planar fields.
*   **Location**: `src/physics/wave_optics.py`
*   **Method**: Solves the Rayleigh-Sommerfeld diffraction integral in the frequency domain.
*   **Usage**:
    *   **Ground Truth Generation**: Used to simulate exact interference patterns (e.g., Single Slit, Double Slit, Airy Disk) to train Neural Holograms or validate stochastic models.
    *   **Hybrid Rendering**: Can be invoked by `DiffractionEdgePrimitive` for high-precision near-field calculation.
*   **Process**:
    1.  **FFT**: Decompose field $U(x,y)$ into plane waves.
    2.  **Transfer Function**: Multiply by propagator $H(f_x, f_y) = \exp(i \cdot k \cdot z \cdot \sqrt{1 - (\lambda f)^2})$.
    3.  **IFFT**: Reconstruct field at target plane $U(x,y,z)$.

---

### **5. The Holographic Layer (Distillation & Inference)**

**New in v2.3**: Workflow for distilling Oracles into Neural Representations.
See `docs/HOLOGRAPHIC_WORKFLOW.md` for full details.

#### **5.1 Component: `NeuralHologram3D`**
*   **Role**: A student network (SIREN) that learns the routing function of complex objects.
*   **Location**: `src/manifold_engine/distillery/neural_hologram.py`
*   **Input/Output**: $(x, \omega, \lambda) \to (\omega', \delta\Omega)$.

#### **5.2 Component: `NeuralHologramPrimitive`**
*   **Role**: Runtime wrapper for the trained network.
*   **Behavior**:
    *   Acts as an AABB in the BVH.
    *   On intersection, queries the network for exit conditions.
    *   "Teleports" rays across the volume in $O(1)$.

---

## **Part II: Detailed Case Studies**

### **Case Study A: The "Split Cube" (Virtual Boundaries)**

**Objective**: Verify that an object split into two convex parts behaves as a single solid optical volume.

1.  **Setup**:
    *   A cube of glass ($n=1.5$) is geometrically sliced in half.
    *   Part A and Part B share a common face at $x=0$.
    *   A ray is fired through the assembly.

2.  **Alchemical Process**:
    *   The importer detects the shared face.
    *   `MaterialCompoundPrimitive` is built with a link: "Exit Face of A -> Entry Face of B".

3.  **Oracle Execution**:
    *   Ray hits Front Face of A. Refracts (Air->Glass).
    *   Ray traverses A. Hits Exit Face (the shared boundary).
    *   **Virtual Boundary Logic**: The primitive sees the link.
        *   Refraction is SKIPPED.
        *   Ray origin is moved to the corresponding point on Part B's Entry Face.
        *   Ray direction is preserved.
    *   Ray traverses B. Hits Back Face of B.
    *   Refraction occurs (Glass->Air).

4.  **Result**: The ray path is identical to that of a solid cube. No internal reflection or refraction artifacts appear.

---

### **Case Study B: The Prism (Spectral Dispersion)**

**Objective**: Verify that white light separates into constituent colors.

1.  **Setup**:
    *   Triangular Prism ($n_{red}=1.51, n_{blue}=1.53$).
    *   White light source (RGB mix).

2.  **Oracle Execution**:
    *   `WavePacket3D` contains 3 spectral bands.
    *   Ray hits entry face.
    *   `ConvexPolyhedronPrimitive` calculates Snell's Law using the **Complex IOR Tensor**.
    *   Since $n$ is a tensor $[N, 3]$, the output `next_direction` is calculated per wavelength?
    *   *Correction*: Currently, standard geometric primitives usually return a single direction. For true dispersion, the primitive must return a *spread* or the packet must handle multi-pathing.
    *   *Current Implementation*: `OracleScheduler` processes vectorized batches. If the IOR tensor causes directions to diverge, the packet's `directions` tensor $[N, 3]$ handles this naturally if $N$ accounts for spectral splitting, or if the packet carries spectral directions $[N, K, 3]$.
    *   *Refinement*: In our current simplified stack, we often simulate dispersion by launching separate packets for separate wavelengths (Monte Carlo Spectral Sampling).

3.  **Result**: Red rays bend less than Blue rays. The detector accumulates them at different spatial locations, forming a rainbow.

---

### **Case Study C: Single Slit Diffraction (Hybrid ASM Validation)**

**Objective**: Verify wave spreading at an aperture using both stochastic and exact methods.

1.  **Setup**:
    *   Slit of width $d = 10 \mu m$.
    *   Coherent green light ($\lambda = 500 nm$).

2.  **ASM Execution (Ground Truth)**:
    *   `AngularSpectrumSolver` takes a binary mask of the slit.
    *   Propagates field by $100 \mu m$.
    *   Resulting intensity profile shows distinct $sinc^2$ lobes.

3.  **Stochastic Execution (Runtime)**:
    *   `DiffractionEdgePrimitive` triggers on rays passing near edges.
    *   Applies random angular perturbation $\theta \approx \lambda/d$.
    *   Accumulated rays approximate the central lobe of the ASM result.

4.  **Conclusion**:
    *   ASM provides the exact reference.
    *   Stochastic model captures the energy spread but misses the subtle destructive interference nulls.
    *   **Future**: Train a `NeuralHologram` on ASM data to predict the exact probability distribution for the stochastic rays.

---

## **Part III: Future Expansion Specs**

1.  **Volume Caustics**: Extending `MaterialCompound` to support volumetric scattering/fog media inside the convex hulls.
2.  **Polarization**: Upgrading `WavePacket3D` to carry Stokes vectors or Jones vectors for simulating birefringence.
3.  **Neural Surrogate**: Once the Oracle is robust, training a Neural Field (NeRF-like) to approximate the `query_manifold` function for real-time performance.
