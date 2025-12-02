# HegriVRU Rendering Pipeline Diagram

This diagram illustrates the **Selective Causality** rendering pipeline, where the "Eye" (Observer) and the "Dwarf" (Emitter) collaborate to resolve the light field via the "Potato" (Hologram) and the Dyadic Green's Function.

```mermaid
graph TD
    subgraph "The Observer (Eye)"
        Eye[Eye / Camera]
        SensorRays[Sensor Rays]
        ShimmerBox[ShimmerBox(Surface Hits r_surf)]
    end

    subgraph "The Emitter (Dwarf)"
        Dwarf[Light Source]
        LightRays[Light Rays]
        BackSiren[Backward Siren<br/>(Input Encoder)]
    end

    subgraph "The Potato (Hologram)"
        Hopfield[Hopfield Router<br/>(Wormhole)]
        FwdSiren[Forward Siren<br/>(Output Decoder)]
        VirtualSources[Virtual Sources<br/>(J_pred at r_pred)]
    end

    %% The Physics (Propagator) - The Bridge
    GreensFunc[Dyadic Green's Function<br/>G(r_surf, r_pred)]
    SurfaceField[Surface Field<br/>E(r_surf)]

    %% Eye Pass
    Eye -->|1. Casts| SensorRays
    SensorRays -->|2. Intersect| ShimmerBox
    
    %% Light Pass
    Dwarf -->|3. Emits| LightRays
    LightRays -->|4. Activate| BackSiren
    
    %% Hologram Logic
    BackSiren -->|5. Query| Hopfield
    Hopfield -->|6. Route| FwdSiren
    FwdSiren -->|7. Predict| VirtualSources
    
    %% Physics Integration (The Bridge)
    VirtualSources -->|8. Source Term| GreensFunc
    ShimmerBox -->|8. Observation Point| GreensFunc
    
    GreensFunc -->|9. Propagate & Sum| SurfaceField
    SurfaceField -->|10. Intensity |E|^2| Eye

    %% Styling
    style Eye fill:#e1f5fe,stroke:#01579b
    style Dwarf fill:#fff9c4,stroke:#fbc02d
    style Hopfield fill:#f3e5f5,stroke:#7b1fa2
    style GreensFunc fill:#e0f2f1,stroke:#00695c
    style ShimmerBox fill:#ffebee,stroke:#c62828
```

## Temporal Sequence (Resolution Order)

This sequence diagram details *when* each component is resolved during a single frame.

```mermaid
sequenceDiagram
    participant Eye as 👁️ Eye (Observer)
    participant Potato as 🥔 Potato (Hologram)
    participant Dwarf as 🕯️ Dwarf (Emitter)
    participant Siren as 🧠 Siren (I/O Point)

    Note over Eye, Dwarf: Frame Start

    rect rgb(225, 245, 254)
        Note right of Eye: 1. Eye Pass (Shimmer Box)
        Eye->>Potato: Cast Sensor Rays
        Potato-->>Eye: Return Surface Hits (r_surf)
        Note right of Eye: "I am looking at these points."
    end

    rect rgb(255, 249, 196)
        Note right of Dwarf: 2. Light Pass (Activation)
        Dwarf->>Potato: Emit Light Rays
        Potato->>Siren: Activate Backward Siren (Input)
        Note right of Dwarf: "I am illuminating these entries."
    end

    rect rgb(243, 229, 245)
        Note right of Siren: 3. Hologram Query
        Siren->>Siren: Hopfield Routing (Wormhole)
        Siren->>Siren: Forward Siren (Decode)
        Note right of Siren: "Specific Input -> Output Point Pair"
    end

    rect rgb(224, 242, 241)
        Note right of Potato: 4. Green's Propagation
        Siren-->>Eye: Dyadic Green's Function G(r_surf, r_pred)
        Note right of Eye: Sum Contributions E = Σ G · J
        Note right of Eye: "Physics connects Potato to Eye."
    end
```

## Pipeline Steps

1.  **Eye Pass (The Shimmer Box):**
    *   The **Eye** casts **Sensor Rays** into the scene.
    *   These rays intersect the scene geometry (the "Potato").
    *   The intersection points $\mathbf{r}_{surf}$ define the **Shimmer Box**—the set of points the eye is currently observing.

2.  **Light Pass (Backside Activation):**
    *   The **Dwarf** (Light Source) emits **Light Rays**.
    *   These rays hit the "back" or "entry" side of the Potato.
    *   The **Backward Siren** encodes these hits into a latent query.

3.  **Hologram Query:**
    *   The **Hopfield Router** (Wormhole) connects the encoded input to a learned output state.
    *   The **Forward Siren** decodes this into **Virtual Sources** ($\mathbf{J}_{pred}$) at predicted exit positions ($\mathbf{r}_{pred}$). These represent the internal light field trying to exit the volume.

4.  **Green's Propagation (Selective Causality):**
    *   The **Dyadic Green's Function** $\overleftrightarrow{\mathbf{G}}(\mathbf{r}_{surf}, \mathbf{r}_{pred})$ acts as the bridge.
    *   It calculates how the wave from each **Virtual Source** propagates to each **Surface Hit** in the Shimmer Box.
    *   This step enforces physics (diffraction, interference, polarization) analytically.

5.  **Image Formation:**
    *   The contributions are summed to form the complex electric field $\mathbf{E}(\mathbf{r}_{surf})$ at the surface.
    *   The intensity $|\mathbf{E}|^2$ is calculated and returned to the Eye as the pixel color.
