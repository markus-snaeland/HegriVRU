# HEGRI: The Volumetric Reality Engine - Manifesto

**Version**: 2.2 (The Wave Optics Update)
**Date**: November 26, 2025
**Paradigm**: Analytic Wave Optics / Exact Physics

---

## **1. The Goal**
**Create a neural network that guarantees specific accuracy with deterministic performance.**

We do not start with the network. We start with the **Truth**.
To train a network that is physically rigorous, we must first build a **Physics Oracle** that is theoretically complete.
*   **No Shortcuts**: We do not cull branches based on heuristics.
*   **No Approximations**: We use quantum-level wave simulation, not rasterization or approximations.
*   **Guaranteed Accuracy**: We use inside knowledge about primitives to prove we are not culling information (e.g., not culling branches that contribute less than $X Joules/$m^2).

---

## **2. The Method: Pure Physics Oracle**
We use pure physics to generate the ground truth. The runtime is an exact analytic/wave optics engine.

### **2.1 Definitions**
*   **Primitive**: Anything that can deliver the **Primitive Contract**.
*   **Primitive Contract**: The set of invariants required to run wavefunctions through a medium (e.g., spatial bounds, frequency bounds, deterministic routing, conservation of energy).
*   **Medium**: Any region that waves can pass through (vacuum, glass, water, concrete, crystal layers).
*   **Form**: A volumetric shape where, within a specific wavelength range, a wave moves "straight".
    *   "Straight" is defined as: Angular rate of change of the wave vector is less than our specified limit $\epsilon(\lambda)$.
    *   **Boundary**: The surface where this condition breaks (e.g., change in refractive index, or high geometric curvature).

### **2.2 The Philosophy of Form**
*   **Forms depend on Frequency**: A table is a form to light, but empty space to a neutrino. A hand feels a table, but radio waves pass through.
*   **Forms are Boundaries**: There are no points in space that are not defined by a form-shaping power (gravity, electromagnetism).
*   **The Volume Bound**: If we know space from $A to $B is part of a form, we know the volume between the planes at $A and $B is "safe" (homogeneous medium), while the space outside is unknown.

---

## **3. Why Are We Doing This?**
**Because it is now feasible to create a model that can perform actual physical experiments with nanoscale accuracy.**

*   **Fraunhofer Spectra**: We want to simulate diffraction patterns exactly.
*   **Double Slit Experiments**: We want to capture interference effects naturally.
*   **Imperfections**: We embrace the subtle. We want to capture the effect of lens imperfections (purple fringes on a Nikon camera), surface roughness, and thermal gradients.
*   **Anti-Sharpening**: We do not "sharpen" the image. We capture the blur, the fringe, and the noise that exists in reality.

---

## **4. Implementation Strategy (The Three Layers)**

### **4.1 The Alchemical Layer (Preparation)**
Before we can simulate, we must **Transmute** the base matter of the world (CAD models, 3MF files, CNC instructions) into **Gold** (Optically Routable Primitives).

*   **Ingestion**: Loading raw geometry ("Lead").
*   **Transmutation**: Decomposing complex meshes into convex sub-volumes and building "Material Compounds" that handle virtual boundaries invisibly.
*   **The Bench Experiment**: The defining recipe that combines transmuting geometry with light sources and detectors to form a testable hypothesis.

### **4.2 The Oracle Layer (Scheduler)**
The **Oracle** is the timeless engine that enforces the laws of physics. It does not "render" a frame; it **schedules** the propagation of energy and phase.

*   **The Scheduler**: Takes a source `WavePacket` and a `Manifold` of primitives. It pushes the packet from interaction to interaction.
*   **Phase Coherence**: Tracks Optical Path Length rigorously ($d\phi = k \cdot n \cdot d$).
*   **Conservation**: The Oracle ensures energy is never created or destroyed, only redirected or transformed.

### **4.3 The Wave Optics Layer (Diffraction)**
When ray approximations fail (at apertures, edges, and holograms), we switch to **Exact Field Propagation**.
*   **Angular Spectrum Method (ASM)**: Solves the scalar wave equation exactly for planar interactions.
*   **Ground Truth**: ASM provides the reference data to calibrate our stochastic ray models.

### **4.4 The Physical Layer (Measurement)**
We do not output pixels. We output **Measurements**.

*   **Retinal Sensor**: A pure, object-oriented sensor composed of `Photoreceptors`.
*   **Analytic Integration**: Uses **Gaussian Beam Integration** (via Error Functions) to compute the exact probability flux entering each pixel. **No aliasing, no binning, full differentiability.**
*   **Interference**: Sums **Complex Amplitudes** (Phasors), enabling true wave interference simulation.

---

## **5. The Roadmap**
1.  **Build the Oracle**: Implement the analytic primitives and the WavePacket3D routing.
2.  **Ingest Geometry**: Load 3MF/STL models and convert them into Primitives via the Alchemical Layer.
3.  **Analyze Forms**: Compute surface curvature to segment geometry into "Forms" and assign error budgets.
4.  **Simulate**: Run wave packets through the system to generate exact physical ground truth (Interference, Diffraction, Polarization).
5.  **Train (Future)**: Only once the Oracle is proven, we train a network to approximate it, using the Oracle's error bounds as the loss function.

---

## **6. Current Stack Implementation**

### **6.1 Alchemical Layer (src/alchemy/)**
*   `ingestion.py`: Loads 3MF files.
*   `transmutation.py`: Convex decomposition logic (Lead -> Gold).
*   `materials.py`: `MaterialProfile` with `SpectralCurve` (Complex IOR).
*   `experiment.py`: `BenchExperiment` definition.

### **6.2 Oracle Layer (src/manifold_engine/)**
*   `oracle.py`: The `OracleScheduler` loop with Phase Tracking and Energy Conservation.
*   `core/data_structures.py`: `WavePacket3D` (with `spread_omega`, `phase`, `amplitude`).

### **6.3 Wave Optics Layer (src/physics/)**
*   `wave_optics.py`: **Angular Spectrum Solver** for rigorous planar field propagation.

### **6.4 Physical Layer (src/primitives/)**
*   `retinal_sensor.py`: The analytic sensor container.
*   `photoreceptor.py`: The analytic integrating element.
*   `diffraction_edge.py`: The Heisenberg Uncertainty primitive (stochastic).

---

**"It is the most utterly stupid thing I could ever do. It's like having an electron microscope and turning on sharpening."**
— *We don't do that. We keep the raw signal.*
