<!-- 2e453a77-5a7e-4023-b0e0-bd74c5e97247 c17d6274-f8c0-4409-89bc-3f39dfc44838 -->
# MVP: Snowman + Light Post Scene

**SCOPE LOCKED** - No additions until this runs.

## Scene Definition (SI Units - meters)

```
LIGHT POST HOLOGRAM:
├── Black tapered cylinder (pole)
│   ├── Base: radius 0.1m at y=0
│   ├── Top: radius 0.05m at y=3.0m  
│   └── Material: absorptive (IOR ~2.5, dark)
└── Glass sphere (lamp)
    ├── Center: y=3.15m (on top of pole)
    ├── Radius: 0.15m
    ├── Material: glass (IOR 1.5)
    └── EMITTER inside (point light at center)

SNOWMAN HOLOGRAM (existing):
├── Bottom sphere: r=0.5m at y=0.5m
├── Middle sphere: r=0.35m at y=1.2m  
├── Head sphere: r=0.25m at y=1.7m
├── Hat cylinders on top
└── Material: ice (IOR 1.31)

SCENE LAYOUT:
├── Snowman at origin (0, 0, 0)
├── Light post at (-2, 0, 1) 
└── Light post at (2, 0, 1)
```

## Implementation Steps

### 1. Create Light Post CSG

In [examples/train_snowman.py](examples/train_snowman.py):

- Tapered cylinder (use two radii or cone approximation)
- Glass sphere on top
- Mark emitter position for training

### 2. Train Light Post Hologram  

- Waves START from emitter (center of glass sphere)
- Propagate outward through glass
- SIREN learns emission pattern with glass refraction

### 3. Simple Scene Render

For MVP, simplified light transport:

- Camera rays hit snowman → query hologram
- Snowman bundles point toward light posts
- Light posts return emission (recursion depth = 1)
- Accumulate and display

### 4. Output

- `lightpost.hegri` - trained light hologram
- `scene_render.png` - snowman illuminated by light posts

### Completed Implementation

**Light Post Training Results:**

- File: `lightpost.hegri` (139 KB)
- PSNR: 57.0 dB (exceeds 50 dB Oracle Retirement threshold)
- Angular Error: 0.122 degrees

**Scene Render:** `scene_render.png` - Snowman illuminated by two light posts

**Key Files Created/Updated:**

- `examples/train_lightpost_scene.py` - Light post + snowman scene training
- `src/manifold_engine/world_hologram.py` - Infinite world streaming manager
- `src/training/wdf_data_generator.py` - WDF training pipeline
- `src/primitives/neural_hologram_primitive.py` - Runtime O(1) hologram
- `train_hologram.py` - Unified CLI for Oracle/WDF training

### To-dos

- [x] Extend WignerTransformer with compute_wigner_2d() for planar fields
- [x] Create WDF training data generator (ASM -> WDF -> samples)
- [x] Implement NeuralHologramPrimitive (IPrimitiveAnchor with SIREN inference)
- [x] Create unified train_hologram.py CLI for Oracle and WDF modes
- [x] Define .hegri export format with weights, bounds, and metadata
- [x] Implement WorldHologramManager for infinite world streaming
- [x] Fix IPhysicsOracle/query_routing interface inconsistencies