# Wigner Holography: The Deep Dive

> **"The Eye asks the World: Who is shining?"**

This document details the theoretical and practical foundations of the **Wigner Bridge** and **Backward Causality** in the HEGRI architecture. It answers the fundamental question of how we render a scene by tracing "Demand" (Causality) rather than just simulating "Supply" (Photons).

---

## 1. The Theory: Wigner Distribution Function (WDF)

The Wigner Distribution Function $W(x, k)$ is the bridge between **Wave Optics** (Interference, Diffraction) and **Ray Optics** (Geometry, Radiance).

### 1.1 The Mathematical Definition
For a complex wave field $\psi(x)$ (the "Wave"), the WDF is defined as:

$$ W(x, k) = \frac{1}{2\pi} \int_{-\infty}^{\infty} \psi(x + \xi/2) \psi^*(x - \xi/2) e^{-ik\xi} d\xi $$

*   **$x$**: Position (Spatial coordinate).
*   **$k$**: Momentum (Spatial frequency / Direction).
*   **$\psi(x + \xi/2) \psi^*(x - \xi/2)$**: The "Auto-Correlation" of the wave field.

**Why this matters:**
The WDF tells us the **Local Spatial Frequency** content.
*   If $W(x, k)$ is a delta function $\delta(k - k_0)$, it's a **Plane Wave** moving in direction $k_0$.
*   If $W(x, k)$ is broad in $k$, it's a **Diffuse/Scattered** field.
*   The value $W(x, k)$ is directly proportional to **Radiance** (Energy flowing through $x$ in direction $k$).

### 1.2 The Bridge: "Ray Probability"
We treat the normalized Wigner function as a Probability Density Function (PDF) for rays.

*   **Positive Regions**: Represent classical ray energy.
*   **Negative Regions**: Represent quantum/wave interference (non-classical).
*   **Bridge Operation**: We smooth/clamp the WDF to valid probability space ($P(x, k) = \max(0, W(x, k))$) to generate training data.

---

## 2. The Snowman Scenario: A Causality Chain (Case Study)

**The Scene:**
*   **Source**: The Sun (8 light-minutes away).
*   **Object**: A Snowman (Diffuse/Subsurface Scattering Hologram).
*   **Sensor**: An Eye with a Lens (Coherent Hologram), 5m away.

**The Goal:**
Determine the color of one pixel on the retina using targeted rendering (backward tracing).

### Step 1: The Demand (Causality Trigger)
The Retinal Pixel $(u, v)$ needs light.
*   **Action**: It generates a backward query wave packet $\Psi_{query}$.
*   **Direction**: Determined by the pixel position relative to the lens center. Let's say $\vec{d}_{eye}$.

### Step 2: The Lens (Coherent Transmission)
The query $\Psi_{query}$ hits the **Lens Hologram**.
*   **Type**: Specular/Refractive (Deterministic).
*   **Input**: Position $x_{lens}$, Direction $\vec{d}_{eye}$.
*   **Query**: `LensHologram.forward(x, d_eye)`
*   **Output**:
    *   **New Direction**: $\vec{d}_{scene}$ (Refracted towards the Snowman).
    *   **Throughput**: $\delta\Omega_{lens}$ (Focusing power). If $>1$, the lens amplifies the "demand" (magnification).
*   **Result**: The query is "teleported" to the front of the lens, now pointing at the Snowman.

### Step 3: The Snowman (Diffuse/Scattered Reflection)
The query hits the **Snowman Hologram** at point $x_{snow}$.
*   **Type**: Diffuse/Subsurface (Stochastic/Wigner).
*   **The Question**: "I am looking at $x_{snow}$ from direction $\vec{d}_{scene}$. **How much light** contributes to this view, and from where?"
*   **Hologram Lookup**: We query the hologram with the **Output Vector** (our view direction).
    *   Input: $(x_{snow}, \vec{d}_{scene})$.
    *   Output: Parameters defining the **Wigner Slice** $W(\vec{k}_{in} | x, \vec{d}_{scene})$.
*   **Interpretation**: This output describes the **BRDF** (Bidirectional Reflectance Distribution Function) effectively. It says: "To light up this pixel, you need light from these directions."

#### Runtime Q&A:
1.  **Is intensity baked into the hologram?**
    *   **NO.** The hologram stores the **Throughput Function** (BRDF/Wigner), not the final light intensity.
    *   It answers "If you shine light from X, I reflect Y%". The Sun's intensity is applied later.
2.  **Is the output a field or one per ray?**
    *   It is **one lookup per sensor ray**.
    *   However, the *value* returned is a distribution (field) over incoming angles.

#### The "Total Contribution" Calculation
We need to connect to the Light Source (The Sun).
1.  **Sun Direction**: We know the Sun is at $\vec{d}_{sun}$.
2.  **Evaluation**: We evaluate the Hologram's output distribution at $\vec{d}_{sun}$.
    *   `Contribution = Hologram.eval(input=d_scene, check=d_sun)`
    *   This returns the **Wigner Magnitude** $W(x, \vec{d}_{sun} \to \vec{d}_{scene})$.
    *   This value is the **Throughput Weight**. It tells us what % of the Sun's energy ends up in the Eye's pixel.

### Step 4: The Source (Illumination)
*   We multiply the **Sun's Intensity** $I_{sun}$ by the **Snowman's Contribution** $W_{snow}$ and the **Lens's Gain** $\delta\Omega_{lens}$.
*   **Final Pixel Value** = $I_{sun} \times W_{snow}(\vec{d}_{sun} \to \vec{d}_{scene}) \times \delta\Omega_{lens}$.

---

## 3. Demo Implementation (Python)

Below is the pseudo-code for the **Targeted Backward Renderer** described above.

```python
def render_snowman_pixel(u, v, lens, snowman, sun):
    """
    Render one pixel (u,v) using Holographic Backward Tracing.
    """
    
    # 1. Generate Eye Ray (The Demand)
    # Pinhole model behind the lens
    eye_pos = torch.tensor([0, 0, 0]) # Retina center
    pixel_pos = torch.tensor([u, v, 0.05]) # 5cm focal distance
    d_eye = normalize(pixel_pos - eye_pos)
    
    # 2. Query Lens Hologram (Coherent)
    # Hit lens at z=0.1
    t_lens = intersect_plane(eye_pos, d_eye, z=0.1)
    x_lens = eye_pos + t_lens * d_eye
    
    # Hologram Query: "Where does this ray go?"
    # Lens is deterministic: 1-to-1 mapping
    d_scene, gain_lens = lens.query(x_lens, d_eye)
    
    # 3. Query Snowman Hologram (Diffuse)
    # Trace ray into scene
    t_snow, x_snow, normal_snow = intersect_scene(x_lens, d_scene, snowman_bounds)
    
    if not t_snow:
        return 0.0 # Sky
        
    # Hologram Query: "Who contributes to this view?"
    # Snowman is diffuse: 1-to-Many mapping (Wigner Distribution)
    # We get a distribution object back
    wigner_dist = snowman.query_distribution(x_snow, -d_scene) # View vector is opposite to ray
    
    # 4. Connect to Sun (Importance Sampling)
    # We ask: "How much of the Sun's light makes it into this distribution?"
    d_sun = normalize(sun.position - x_snow)
    
    # Check visibility (Shadow ray)
    if is_occluded(x_snow, d_sun):
        return 0.0
        
    # Evaluate Throughput
    # This is the W(x, k) value for k = d_sun
    throughput = wigner_dist.evaluate(d_sun) 
    
    # 5. Final Intensity
    # Radiance = Sun * Throughput * Lens_Gain
    pixel_value = sun.intensity * throughput * gain_lens
    
    return pixel_value
```

---

## 4. The Training Process (Step-by-Step)

How do we build the Snowman Hologram to answer Step 3?

### Phase 1: Manifold Discovery (The "Ask")
We surround the Snowman geometry with a Bounding Box (AABB).
1.  **Probe**: We fire millions of "Probe Rays" into the AABB from all directions.
2.  **Physics**: The Oracle (Wave Solver / Path Tracer) simulates the light hitting the snow, scattering inside (subsurface), and exiting.
3.  **Capture**: We record pairs of **(Incoming Ray, Outgoing Ray)**.
    *   For diffuse objects, one Incoming Ray produces a *spray* of Outgoing Rays (and vice versa).
    *   We use the **Wigner Transformer** on the exit wavefield to capture this spray as a probability distribution.

### Phase 2: Distillation (The "Compression")
We train the SIREN network to learn this mapping.
*   **Inputs**: Exit Position $x$, Exit Direction $\omega_{out}$ (The "View").
*   **Outputs**: A latent code or distribution parameters that reconstruct the probability of incoming light directions $\omega_{in}$.
*   **Loss Function**: We minimize the **Kullback-Leibler Divergence** (or MSE of Wigner values) between the Network prediction and the Oracle truth.

### Phase 3: Validation & Serialization
After training converges (Loss < 0.001):
1.  **Validation Render**: We run a targeted render (like the demo) to verify the hologram produces correct images.
2.  **Serialization**: We save the trained primitive to a `.hegri` file for runtime use.

```python
# Save
lens_hologram.save("lens_v1.hegri")
snowman_hologram.save("snowman_v1.hegri")

# Runtime
renderer.load_scene(["lens_v1.hegri", "snowman_v1.hegri"])
```

---

## 5. The Holographic Renderer (Runtime Engine)

The `HolographicRenderer` is the dedicated engine that executes the runtime causality chain.

### Responsibilities
1.  **Scene Graph Management**: Loading `.hegri` files and organizing them (e.g., BVH) for fast intersection.
2.  **Ray Generation**: Creating "Demand" rays from sensor specifications.
3.  **Backward Tracing Loop**:
    *   Intersect Ray with Scene.
    *   Query Hologram at hit point.
    *   Connect to Light Sources.
4.  **Batching**: Executing neural inference in massive batches (e.g., 1M rays) for GPU efficiency.

### Architecture
*   **Input**: Sensor Config, Scene Graph (List of `NeuralHologramPrimitive`).
*   **Output**: Image Buffer.
*   **Core Loop**: Recursive Backward Path Tracing (up to `max_bounces`).
    *   Step 1: Trace Active Rays against Scene AABBs.
    *   Step 2: Group hits by Object ID.
    *   Step 3: Batch Neural Inference to find `next_direction` and `throughput`.
    *   Step 4: If `coherent` (Lens), spawn next bounce. If `diffuse` (Snowman), connect to Lights and terminate.
*   **Zero Physics Simulation**: All complex interactions (refraction, diffraction) are baked into the network weights.

This separation ensures the runtime is lightweight and deterministic ($O(1)$ per pixel interaction), while all complex physics (Wigner, Wave Optics) are front-loaded into the Training phase.

### Reference Implementation
See `src/manifold_engine/rendering/holographic_renderer.py` and the validation script `examples/demo_holographic_renderer.py`.
