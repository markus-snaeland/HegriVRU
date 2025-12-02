# **Volumetric Engine Technical Specification**

Codename: Manifold-3D  
Version: 6.0 (The Final Implementation Handover)  
Status: Definitive Architecture \- Functional Specification

## **1\. Core Data Structures (The Tensor Ontology)**

We utilize **Batched Tensors** representing physical wave properties and routing metrics. The fundamental unit of computation is the WavePacket, not the Ray. This distinction is critical: a Ray is a geometric abstraction of infinite precision, whereas a WavePacket is a physical entity carrying energy, finite uncertainty, and spectral breadth.

### **1.1 The Wave Packet (RayBundle)**

* **Concept:** A probabilistic volume of energy moving through the plenoptic function. It represents a "cone of causality" rather than a single line.  
* **Construct:** Struct of Tensors optimized for coalesced GPU memory access (Structure-of-Arrays layout).  
* **Fields:**  
  * origins: Tensor\[N, 3\] (World Space Position). High-precision floats (FP32 or FP64) are required here to prevent "jitter" at large scene scales.  
  * directions: Tensor\[N, 3\] (Normalized Mean Vector). Represents the centroid of the propagation cone.  
  * spread\_angle: Tensor\[N, 1\] (The cone aperture / uncertainty). This value increases with distance and scattering events, effectively tracking the **entropy** of the beam. High spread triggers lower MIP-map levels in texture lookups.  
  * wavelengths: Tensor\[N, 1\] (Spectral frequency). Used to index into dispersive Routing Manifolds (e.g., calculating separate indices of refraction for Red vs. Blue light).  
  * amplitudes: Tensor\[N, Bands\] (Spectral Energy). A discrete approximation of the continuous Spectral Power Distribution (SPD).  
  * optical\_depth: Tensor\[N, 1\] (Accumulated extinction $\\int \\sigma\_t$). Used for early-ray termination; once depth exceeds a threshold (e.g., 10.0), the packet is statistically dead.  
  * coherence\_mask: BoolTensor\[N, 1\] (True if wave is coherent). Flags whether phase information must be preserved for interference/diffraction calculations.

### **1.2 The Routing Tensor (RoutingTensor)**

* **Concept:** The deterministic output of a Primitive's Manifold Lookup. This tensor encapsulates the result of a "Physics Query" without requiring the caller to understand the internal geometry of the primitive.  
* **Fields:**  
  * next\_direction: Tensor\[N, 3\] (The deterministic exit vector). For a sphere, this is the result of the analytic refraction formula. For a neural field, it is the output of the Flow Network.  
  * surface\_normal: Tensor\[N, 3\] (Gradient $\\nabla \\Phi$). Essential for Fresnel calculations and shading. In neural SDFs, this is derived via auto-differentiation w.r.t input coordinates.  
  * geometric\_depth: Tensor\[N, 1\] (Distance to boundary). The Euclidian distance the ray travels *inside* the primitive before exiting.  
  * angular\_divergence: Tensor\[N, 1\] (Local Lipschitz constant $\\|\\nabla \\theta\\|$). The "Ticket Price." This scalar represents how much the output vector changes given a perturbation in the input vector. High divergence implies a chaotic or focusing system (lens/caustic) requiring super-sampling.  
  * material\_id: Tensor\[N, 1\] (Pointer to the substance lattice). Allows the geometry to be decoupled from the material (e.g., the same "Sphere" logic can route light for Glass, Water, or Diamond).

### **1.3 The Material Tensor (MaterialTensor)**

* **Concept:** The raw output of the Infinite Substance Field.  
* **Shape:** \[N, 8\]  
* **Channels:**  
  * \[0\]: Refractive Index ($n(\\lambda)$).  
  * \[1\]: Absorption Coefficient ($\\sigma\_a$).  
  * \[2\]: Scattering Coefficient ($\\sigma\_s$).  
  * \[3\]: Phase Function Anisotropy ($g$).  
  * \[4-7\]: Emissive Radiance / Albedo.

## **2\. The Primitive Contract (IPrimitiveAnchor)**

**Phase 0: The Ground Truth Oracle.** Every object in the scene, whether an atomic sphere or a deeply nested CSG result, **must** fulfill this contract. This guarantees that the Neural Model is always anchored in deterministic bounds and prevents the "hallucination" artifacts common in purely neural renderers.

### **2.1 Functional Specification**

A Primitive is a volumetric function $P$ that provides three deterministic guarantees:

1. **Spatial Bound:** $P_{bounds} \supseteq \{x | \Phi(x) > 0\}$ (Strict containment). The primitive must provide a conservative Axis-Aligned Bounding Box (AABB). This allows the **Sentry Proxy** to cull empty space with conservative guarantees.
2. **Frequency Bound:** $P\_{freq} \\ge \\max(\\|\\nabla \\Phi\\|)$ (Nyquist limit). The primitive must report the maximum frequency of its internal features. This prevents aliasing by allowing the renderer to enforce the Nyquist sampling theorem.  
3. **Routing Determinism:** For any input ray $r$, $P\_{route}(r)$ is $C^0$ continuous (or explicitly signals discontinuity). This continuity requirement ensures that the "Routing Manifold" can be approximated by neural networks (which struggle with discontinuities) or handled explicitly by the CompositionOperator.

### **2.2 Interface Definition**

class IPrimitiveAnchor(Protocol):  
    """  
    The Non-Negotiable Contract.  
    Implemented by AnalyticSphere, NeuralFish, and CSGDifference.  
    """  
    def get\_existence\_domain(self) \-\> AABB:  
        """  
        Returns the strict spatial bounding volume.  
        Guarantees: Density(x) \== 0 for all x outside this box.  
        """  
        ...

    def query\_manifold(self,   
                       local\_rays: RayBundle,   
                       lod\_budget: Tensor) \-\> RoutingTensor:  
        """  
        The Core Operator.  
        Given a bundle of rays, returns the exact routing.  
          
        Args:  
            local\_rays: Rays transformed into the primitive's local space.  
            lod\_budget: The 'Ticket Price' the renderer is willing to pay.  
                        If budget \< required\_complexity, primitive returns  
                        a low-res approximation (LOD degradation).  
        """  
        ...

    def get\_lipschitz\_bound(self, local\_region: AABB) \-\> float:  
        """  
        Returns the maximum rate of change (frequency) within a region.  
        Used by the Distillery to set the Sampling Rate.  
          
        Example: For a sphere of radius R, this returns 1/R (Curvature).  
        For a fractally rough surface, this returns the max frequency   
        of the displacement map.  
        """  
        ...

## **3\. The Dynamic Mapper (DerivedManifold)**

**Concept:** The Operator is not a runtime calculation; it is a **Compiler**. It takes two IPrimitiveAnchors and synthesizes a new IPrimitiveAnchor (The Derived Primitive). This shifts the complexity of CSG (Constructive Solid Geometry) from per-pixel runtime evaluation to a pre-computation or "Just-In-Time" compilation step.

### **3.1 The Composition Logic**

The Derived Primitive D \= Op(A, B) implements the Contract by logically combining the guarantees of A and B.

#### **Spatial Bound Logic (The Constructive Geometry)**

* **Union (**$A \\cup B$**):** $D\_{bounds} \= \\text{AABB}(A\_{bounds}, B\_{bounds})$. The bounding box expands to contain both children.  
* **Intersection (**$A \\cap B$**):** $D\_{bounds} \= \\text{Overlap}(A\_{bounds}, B\_{bounds})$. The bounding box shrinks to the intersection. If overlap is null, the node is culled entirely.  
* **Difference (**$A \- B$**):** $D\_{bounds} \= A\_{bounds}$ (Conservative bound). Note that we do *not* shrink the bounds for subtraction, as determining the new tight bound is computationally expensive and often non-convex.

#### **Routing Logic (The Vector Gating)**

The query\_manifold function of the Derived Primitive executes the **Dynamic Map**. This is the "Shader Logic" for physics:

1. **Evaluate Densities:** Query $\\rho\_A \= A.\\text{density}(p)$ and $\\rho\_B \= B.\\text{density}(p)$ at the ray's entry point.  
2. **Determine Dominance (The "Switching Function"):**  
   * If $\\text{Op}(\\rho\_A, \\rho\_B)$ results in "Void" (e.g., inside the hole of a donut), return **Identity Route** (pass through/no refraction).  
   * If $\\rho\_A$ dominates (Standard Space), route via $A.\\text{route}(p)$. The "Parent" handles the physics.  
   * If $\\rho\_B$ dominates (The Cut), route via $B.\\text{route}(p)$ (usually inverted). This handles the "Material-on-Cut" logic—the cut surface inherits the curvature of the cutter but the material of the parent.  
3. **Boundary Handling:**  
   * At the exact manifold intersection where $\\rho\_A \\approx \\rho\_B$, the **Angular Divergence** theoretically spikes to $\\infty$ (a sharp edge). The Derived Primitive must report this spike to the Distillery. This triggers the **Fidelity Amplifier** to spawn sub-pixel samples, ensuring the sharp edge is anti-aliased perfectly rather than appearing jagged.

### **3.2 Signal Propagation (The Cone Math)**

How does the Derived Primitive propagate a **Frequency Cone**? This is essential for determining if a beam of light stays coherent or scatters.

* **Input:** Cone defined by $(P, \\vec{V}, \\alpha)$ where $\\alpha$ is the spread angle.  
* **Interaction:**  
  * Primitive A (e.g., Convex Lens) acts as a **Compressor**: $\\alpha' \= \\alpha \\cdot \\text{Curvature}\_A$. It focuses the cone, reducing spread (until the focal point).  
  * Primitive B (e.g., Box Cutter) acts as a **Clipper**. It does not change the spread angle but masks the *amplitude* distribution across the cone's cross-section.  
* **Derived Output:**  
  * The output is a **Fragmented Cone**. The Derived Primitive returns a list of sub-cones or a single bounding cone with a "validity mask" (Section 1.1 active\_mask).  
  * **Math:** $C\_{out} \= \\{ r \\in C\_{in} | \\text{Op}(A(r), B(r)) \= \\text{Valid} \\}$

## **4\. The Holographic Distillation Pipeline**

This section details the methodology for converting Contract-Bound Primitives into **Contribution-Aware Neural Holograms**. This pipeline replaces the traditional concept of "Training" with "Compression."

### **4.1 Phase 1: Contribution Manifold Discovery (Reverse Tracing)**

We do not train on uniform grids, which wastes capacity on empty space or interiors that are never seen. We reverse-trace from the **Retinal Plane** to discover the exact set of spacetime queries required for a specific scene configuration.

* Logic:  
  $$ S\_{contrib} \= { (x, \\vec{\\omega}, t) \\mid \\text{Trace}(Retina) \\cap Primitive \\neq \\emptyset } $$  
* **Mechanism:**  
  * Iterate Camera Pixels $\\rightarrow$ Generate Importance Cones.  
  * Traverse Scene Graph using the AABB hierarchy.  
  * **Log Hits:** If a Cone hits Primitive $P$, add the intersection tuple $(x\_{local}, \\omega\_{local}, t)$ to $P$'s Contribution Set. This set represents the **Sparse Manifold** of relevant physics.  
* **Output:** A sparse, structured 6D Manifold (Position \+ Direction \+ Time) representing exactly *what* needs to be learned. This solves the "Curse of Dimensionality" by reducing the problem space to only the populated manifold.

### **4.2 Phase 2: Structured Importance Sampling**

We generate training data **only** from the Contribution Manifold ($S\_{contrib}$), stratified by the Primitive's Lipschitz guarantees. This ensures we don't under-sample complex regions (like caustics) or over-sample flat regions.

* Sampling Density Function:  
  $$ \\rho\_{sample}(x) \\propto \\frac{\\sin(\\alpha)}{r^2} \\cdot \\delta\_\\theta(x) $$  
* **Strategies:**  
  * **Analytic Primitives:** Sample proportional to curvature (high $\\delta\_\\theta$). The sphere's edge gets more samples than its center.  
  * **Derived Primitives:** Explode sampling density near the boolean boundary. Since we know the analytic equation of the cut, we can force the network to learn the sharp transition perfectly.  
  * **Neural Primitives:** Use the latent trajectory bounds to sample the deformation zone.  
* **Theorem:** A training set $T \\subset S\_{contrib}$ exists such that interpolation error $\<\\epsilon$ with a dataset size of $O((\\delta\_{\\theta\_{max}}/\\epsilon)^3)$. This proves the efficiency of the method.

### **4.3 Phase 3: The Neural Hologram Architecture**

The network predicts the entire **RoutingTensor \+ MaterialTensor** in a single forward pass, conditioned on the Contribution structure.

class NeuralHologram(nn.Module):  
    def \_\_init\_\_(self, bounds: AABB, freq\_bands: int):  
        super().\_\_init\_\_()  
        self.freq\_encoder \= SinusoidalEncoder(freq\_bands)  
        self.hashgrid \= TCNNHashGrid(bounds)  
        self.siren \= SIREN(hidden=256, layers=8)  
        self.latent\_proj \= nn.Linear(1, 128\) 

    def forward(self, x\_local: Tensor, omega\_in: Tensor, t: Tensor) \-\> RoutingTensor:  
        """  
        Directly predicts the Optical Result, bypassing internal ray-marching.  
        """  
        enc \= self.freq\_encoder(x\_local, omega\_in)  
        h \= self.hashgrid(enc) \+ self.latent\_proj(t)  
        out \= self.siren(h)  
          
        return RoutingTensor(  
            next\_direction \= normalize(out\[..., 0:3\]),  
            angular\_divergence \= softplus(out\[..., 3\]),  
            surface\_normal \= normalize(out\[..., 4:7\]),  
            material\_props \= out\[..., 7:\]  
        )

### **4.4 Phase 4: Holographic Baking (Static Optimization)**

For static sub-trees or finalized animations, we bake the Contribution Manifold into a **Frozen Tensor Structure**. This is the ultimate optimization step.

* **Mechanism:**  
  * **Analytic:** Bake the exact caustic manifold into a lookup table (Texture 3D).  
  * **Neural:** Distill the NeuralHologram network into a raw HashGrid or TensoRF volume.  
* **Result:** Runtime inference becomes a memory fetch ($O(1)$), eliminating the neural overhead (matrix multiplication) for most of the scene. The GPU effectively "streams" the physics from memory.

## **5\. Inference: The Retinal Oracle (Phase 5\)**

The final rendering step is a **Plenoptic Query** against the distilled Holograms. This replaces the "Render Loop" with a "Query Loop."

### **5.1 Functional Specification**

The Oracle does not "trace rays" in the traditional Monte Carlo sense (bouncing randomly). It queries the **Neural Hologram** for the specific spectral radiance arriving at the eye from a specific direction.

class RetinalOracle(Protocol):  
    def render\_frame(self, camera: Camera, t: float) \-\> Image:  
        \# 1\. Adaptive Sampling based on Ticket Price  
        samples \= generate\_adaptive\_samples(camera, epsilon\_angle)  
          
        \# 2\. Parallel Query  
        \# Transforms rays to local space of each active Primitive/Hologram  
        results \= query\_hologram\_batch(scene.root, samples, t)  
          
        \# 3\. Integration  
        \# Sum radiance weighted by sample importance  
        return integrate\_samples(results)

### **5.2 The Query Logic (query\_hologram)**

1. **Kinematics:** Transform global query $x\_{world}$ to local space $x\_{local} \= T(t)^{-1} \\cdot x\_{world}$.  
2. **Lookup:** Query the **NeuralHologram** (Baked or Live). This returns the exit vector and energy loss.  
3. Integration:  
   $$ L\_{out} \= \\int\_{\\Omega} Hologram(x\_{local}, \\omega\_{in}) \\cdot \\text{Visibility} $$  
   Note: Visibility is checked via the Sentry Proxy to determine if the path is occluded.  
4. **Divergence Check:** If Hologram.divergence \> threshold, trigger the **Fidelity Amplifier** (Section 5.3 of Spec v4.0) to spawn sub-queries. This is the recursive step that allows for infinite zoom.

## **6\. Summary: The Full Pipeline Table**

| Step | Input | Output | Error Bound | Status |
| :---- | :---- | :---- | :---- | :---- |
| **0\. Primitive** | Analytic/Derived Math | Contract-Compliant Oracle | 0 (Exact) | **Done** |
| **1\. Discovery** | Camera \+ Scene \+ $\\epsilon$ | Contribution Manifold (6D) | Exact | **Pending** |
| **2\. Sampling** | Contrib Manifold \+ Contract | Training Set $T$ | Provable Coverage | **Pending** |
| **3\. Training** | Set $T$ \+ Ground Truth | NeuralHologram Network | $L\_2 \< 10^{-6}$ | **Pending** |
| **4\. Baking** | Static NeuralHologram | Frozen HashGrid / Tensor | 0 (Post-Bake) | **Future** |
| **5\. Inference** | Pixel \+ Time | Spectral Radiance | $\< \\epsilon\_{angle}$ | **Goal** |

