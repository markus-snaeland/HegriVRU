"""
Procedural Generation Module
============================

Contains procedural generators for complex geometry:
- Fractal trees (L-System, Space Colonization)
- Terrain (snow, ground planes)
- Animation trajectories (wind, juggling)
"""

from .fractal_trees import (
    LSystemEngine,
    SpaceColonizationEngine,
    FractalTree,
    TreeProfile,
    BranchSegment,
    LeafCluster,
    PINE_PROFILE,
    OAK_PROFILE,
    create_pine_tree,
    create_oak_tree,
    smooth_min,
    sdf_capsule,
    sdf_sphere,
    sdf_cone,
)

from .terrain import (
    SnowyGround,
    SnowMaterialProperties,
    create_snowy_ground,
    fbm_3d,
    smooth_noise_3d,
)

from .juggling import (
    JugglingBall,
    JugglingPattern,
    JugglingTrajectory,
    JugglingBallsStatic,
    create_juggling_balls,
)

