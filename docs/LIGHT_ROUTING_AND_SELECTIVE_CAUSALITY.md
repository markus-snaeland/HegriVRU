# Light Routing and Selective Causality

*A corollary of Völuspá for neural light transport*

This booklet explains how HegriVRU routes light using sirens, dwarfs, and potatoes, and how this maps to standard rendering terminology (light transport, radiance fields, and routing).

It is meant to be read alongside `QUANTUM_LIGHT_COROLLARY.md`.

---

## 1. Cast of Characters

### 1.1 The Dwarf with a Lamp (Lucifer)

**Story:** A small dwarf walks through the world with a bucket of light. Wherever he goes, he can pour light onto objects.

**Technical role:**
- Point / area / environment light source.
- Emits **light quanta** (`LightQuanta`): positions, directions, wavelengths, polarizations, intensities.
- Is effectively a **mobile emitter** that can be treated as a tiny neural siren itself (a learned or procedural emission pattern).

### 1.2 Potatoes (Holographic Objects)

**Story:** Potatoes are volumetric or surface objects that can bend, scatter, and route light. Each potato has sirens living on and in it.

**Technical role:**
- A potato is a **learned hologram** of an object:
  - For transparent / volumetric potatoes: a **Neural Ray Transfer Field** (NRTF) implemented by `HopfieldRayTransfer3D`.
  - For purely shiny surfaces: a **Neural Surface Response** ("shiny siren" cousin; conceptually a BRDF/BTDF field).
- Each potato instance is represented by `HolographicInstance` (position, radius, memory, and its model).

### 1.3 Sirens (Neural Heads)

**Story:** Sirens stand at the surface of each potato. Some look into the past, some look into the future. Together they can stop a beam of light in mid-air, examine it, and decide where it wants to go.

**Technical role:**
- Implemented by SIREN-based neural networks (periodic activation MLPs) inside `neural_hologram.py`.

There are three main types:

1. **Backward Siren (Input Encoder / Trunk)**
   - Looks "back" along an incoming ray towards its source.
   - Encodes the **incoming wave state**:
     - Position on the surface / in the volume.
     - Direction of arrival.
     - Wavelength.
     - Polarization.
   - Implemented as the **trunk** of `HopfieldRayTransfer3D`.

2. **Wormhole Siren (Hopfield Router)**
   - Lives inside transparent or volumetrically sparse potatoes (glass, fog, water).
   - Represents a **latent routing manifold**:
     - Keys: learned **entry conditions**.
     - Values: learned **exit states**.
   - Implemented as `HopfieldLayer`:
     - Energy: `E = β · QKᵀ`.
     - Attention: `softmax(E)`.
     - Output: `Attn · V`.

3. **Forward Siren (Output Decoder / Head)**
   - Looks "forward" towards potential sensors (eyes, cameras, other holograms).
   - Decodes the latent exit state into a **full wave state**:
     - Exit position.
     - Exit direction.
     - Exit polarization.
     - Optical path length (OPL).
     - Amplitude / intensity factor.
   - Implemented as the **head** of `HopfieldRayTransfer3D`.

### 1.4 The Eye (Sensor)

**Story:** The Eye wakes up and asks the world Who is shining in my eye?

**Technical role:**
- Camera or sensor that:
  - Emits **sensor rays** into the world (view rays).
  - Records visible hit points and directions.
  - Defines the current **causality slice** of the world (what matters this frame).

### 1.5 The Shimmer Box

**Story:** The Eye does not rudely interrogate the whole world. Instead, it paints only the parts that bend light in interesting ways with a gentle shimmer.

**Technical role:**
- A per-frame buffer of **sensor-ray hit points** that are:
  - Visible from the current camera viewpoint, **and**
  - Involving non-trivial transport (refraction, transmission, volumetric effects).
- These hits define *where* holograms are allowed to engage.

Implementation-wise, this is a conceptual structure on top of:
- Sensor ray casting / intersection logic.
- A filter that only keeps hits on objects tagged as **holographic/light-bending**.

---

## 2. Standard Terminology Mapping

To make this corollary legible to rendering folks:

- **Light Transport**
  - Standard: Solving the rendering equation, tracing paths of radiance through space.
  - HegriVRU: Approximated by a **Neural Transport Operator** (NRTF) per potato.

- **Radiance Field / Neural Field**
  - Standard: Learn a function `F(x, d) → radiance`.
  - HegriVRU: Learn a function `H(x, d, λ, pol) → full wave state` with an internal **Hopfield router**.

- **Bidirectional Path Tracing / Light Transport**
  - Standard: Combine eye paths (sensor rays) and light paths (light emission) via path-space connections.
  - HegriVRU: Implemented as **selective routing**:
    - Eye defines the **Shimmer Box** (where exits are relevant).
    - Dwarf defines **active light inputs**.
    - Only when both ends agree (front shimmer + back activation) is a wormhole allowed to carry light.

We can think of the full system as a **Neural Light Router over Path Space**.

---

## 3. Who is Looking Back, and Why?

### 3.1 The Backward Siren (Why it exists)

The Backward Siren is necessary because the hologram has no knowledge of actual runtime lights during training.

- During training, the oracle only answers: *If light arrived here like this, where would it go?*
- At runtime, **new dwarfs** can appear anywhere.
- To handle this, the Backward Siren:
  - Encodes the incoming condition (position, direction, wave state) into a **latent query** (the Quantum Vibe).
  - This query is entirely agnostic about where the light came from; it only encodes *what it feels like* at the entry point.

This makes the system **source-agnostic**: any light source that produces the right local wave state can use the same wormholes.

### 3.2 The Forward Siren (Why it exists)

The Forward Siren is necessary to **decode** the latent routing decision into the physical exit:

- It answers: *If a wormhole agrees that this is a valid path, what is the observable outcome?*
- It provides the full wave state for the next segment of transport or for direct capture by the Eye.

### 3.3 The Wormhole Siren (Why routing is separate)

Separating the router (Hopfield) from the heads (SIRENs) has two important consequences:

1. **Combinatorial reuse of paths**
   - The same set of wormholes can serve many different dwarfs.
   - The network no longer memorizes individual paths; it memorizes **classes of routes**.

2. **Visibility-aware activation**
   - Because wormhole patterns are explicit, we can selectively activate them based on the Eye and the Dwarf.

---

## 4. Selective Causality: Who is Allowed to Route Light?

The key rule of the system is:

> **Only front-facing shimmer sirens with activated backsides are allowed in the shimmer box.**

Translated:

1. **Front-facing shimmer** (Eye → Potato)
   - The Eye sends sensor rays into the world.
   - Wherever these rays pass through or exit a potato in a way that involves non-trivial transport (bending, scattering, refraction), the potato's **front siren** marks those exit points as shimmered.

2. **Backside activation** (Dwarf → Potato)
   - Dwarf rays (light quanta) hit the potato.
   - The Backward Siren encodes those hits into latent queries.
   - We consider a backside region *activated* if it has non-zero light incident in the current frame.

3. **Shimmer Box Membership**
   - A hologram entry (or equivalently, a wormhole pattern, or an input batch element) is allowed to transport light **only if**:
     - Its **front side** is shimmered (visible/relevant to the current Eye), **and**
     - Its **back side** is activated by light from a dwarf.

Formally, this is a logical AND over two masks:

- `front_shimmer_mask` — from sensor-ray and exit-manifold intersection.
- `back_activation_mask` — from incident light intensity / Hopfield attention activity.

`shimmer_box_mask = front_shimmer_mask & back_activation_mask`

Only entries with `shimmer_box_mask == True` are allowed to contribute to the final image.

This is **selective causality**: only routes consistent with both the Eye and the Dwarf are realized.

---

## 5. Why the Dwarf is Not Creepy

The Dwarf might sound like a magic, omniscient light source—but he is actually very modest:

- He **does not** look into the potatoes.
- He only pours light onto the world in the usual way (emission).
- It is the potatoes' Backward Sirens that interpret his light at their surfaces.

Causality is preserved because:

- The Eye only influences **which routes are read out**, not which physics exist.
- The Dwarf only influences **which entries are lit**, not where they go.
- The wormholes were learned **before** the Dwarf ever appeared.

The Eye and the Dwarf merely agree on which subset of pre-learned possibilities to realize.

---

## 6. The Potatoheads (Who Lives Where)

We can categorize potatoes/sirens by their material behavior:

1. **Wormhole Sirens (Volumetric / Transparent)**
   - Live in glass, fog, water, participating media.
   - Use `HopfieldRayTransfer3D` to model complex internal routing.

2. **Shiny Sirens (Surface Only)**
   - Live on reflective and refractive surfaces (metals, dielectrics, polished glass).
   - Conceptually: neural BRDF/BTDF, no volumetric Hopfield.
   - Can hand off to wormhole sirens when transmission enters a volumetric potato.

3. **Diffuse Potatoes (Simple Surfaces)**
   - May use simpler neural fields or classic shading.
   - Typically do not participate in shimmer-based routing except as endpoints.

In all cases, the **shimmer logic** remains the same: only potatoes whose exits are shimmered and whose entries are lit are allowed to route light.

---

## 7. Relation to Classical Algorithms

- **Bidirectional Path Tracing (BDPT):**
  - BDPT explicitly builds eye paths and light paths and connects them.
  - Our system implicitly builds a *space of connections* (wormholes) during training, and only instantiates those connections that satisfy the shimmer rule.

- **Photon Mapping:**
  - Photon mapping stores photons from light sources in a structure and queries them during rendering.
  - Our light memory (`HolographicMemory` + Hopfield) is a **neural photon map** with learned routing instead of geometric queries.

- **Neural Radiance Caching / NLFs:**
  - Similar in spirit, but here the routing is explicit and queryable (via attention weights and `analyze_wormholes`).

---

## 8. The Corollary of Völuspá

In the myth, Urður, Verðandi, and Skuld are the Norns who weave fate: past, present, and future.

In HegriVRU, the sirens play a similar role in the web of light:

- **Backward Siren (Urður):** Looks into the *past* of a ray—where it came from, what wave state it carries.
- **Wormhole Siren (Verðandi):** Decides, in the *present*, which potential paths are realized.
- **Forward Siren (Skuld):** Determines the *future* of the photon—where it will appear and how it will be seen.

> *Hegri er óminnis hegrinn*: the heron of forgetfulness.

We do not remember individual light paths. Instead, we learn and recall only the structure of how light **could** flow. Runtime dwarfs and eyes pick which threads of this web to bring into being.

---

*HegriVRU Light Routing & Selective Causality Booklet*

*Version 1 — November 2025*