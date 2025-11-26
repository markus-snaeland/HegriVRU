"""
Ingestion (Alchemy)
===================

Imports 3D Manufacturing Format (.3mf) files and converts them into
optical primitive hierarchies suitable for HegriVRU.

Process:
1. Load 3MF file via Trimesh.
2. Extract world-space meshes.
3. Group by material.
4. Apply MeshRestorer pipeline (Segmentation -> RANSAC Fitting -> Regularization -> Pattern Detection).
5. Build MaterialCompoundPrimitive for each object.
"""

import trimesh
import numpy as np
import torch
from typing import List, Dict, Union
import logging
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.contracts import IPrimitiveAnchor
from src.alchemy.restoration import MeshRestorer, RestoredPrimitive
from src.alchemy.transmutation import greedy_decompose, compute_adjacency_graph
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive
from src.primitives.material_compound import MaterialCompoundPrimitive
from src.primitives.composite import CompositePrimitive
from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D, AnalyticCylinder3D, AnalyticCone3D
from src.primitives.analytic_extrusion import AnalyticExtrusion3D
from src.primitives.analytic_pattern import AnalyticPattern3D
from src.primitives.general_csg import GeneralCSGPrimitive
from src.primitives.csg_core import CSGOperation

logger = logging.getLogger(__name__)

class ThreeMFImporter:
    """
    Handles importing and processing of 3MF files.
    """
    
    def __init__(self, device: Union[str, torch.device] = 'cpu', use_restorer: bool = True):
        self.device = torch.device(device)
        self.use_restorer = use_restorer
        
        if use_restorer:
            # Thresholds tuned for normalized scale (~0.1m)
            self.restorer = MeshRestorer(
                angle_threshold=np.deg2rad(30),
                fit_threshold=0.0005, # 0.5mm tolerance
                min_patch_area=1e-8   # Allow small features
            )
        else:
            self.restorer = None

    def load(self, file_path: str, decompose: bool = True) -> IPrimitiveAnchor:
        """
        Load a 3MF file and return a root primitive (Composite).
        
        Args:
            file_path: Path to .3mf file.
            decompose: If True, performs greedy decomposition.
            
        Returns:
            CompositePrimitive containing all objects in the scene.
        """
        try:
            # trimesh handles 3mf loading (usually requires 3mf-support or just unzipping XMLs)
            scene = trimesh.load(file_path, force='scene')
        except Exception as e:
            logger.error(f"Failed to load 3MF file: {e}")
            raise

        primitives: List[IPrimitiveAnchor] = []
        
        # Extract individual meshes with world transforms applied
        meshes = scene.dump(concatenate=False)
        
        if isinstance(meshes, trimesh.Trimesh):
            meshes = [meshes]
            
        logger.info(f"Loaded {len(meshes)} meshes from {file_path}")
        
        # --- Normalize Scene (Center & Scale) ---
        all_verts = [m.vertices for m in meshes if hasattr(m, 'vertices')]
        if all_verts:
            all_verts = np.vstack(all_verts)
            min_b = all_verts.min(axis=0)
            max_b = all_verts.max(axis=0)
            center = (min_b + max_b) / 2
            size = np.max(max_b - min_b)
            
            # Scale to approx 10cm (0.1m) to fit in standard view/physics
            target_size = 0.1
            scale = target_size / (size + 1e-9)
            
            logger.info(f"Normalizing Scene: Center={center}, Original Size={size:.4f}")
            logger.info(f"Applying Scale: {scale:.4f} -> Target Size: {target_size}m")
            
            # Transform: Scale * (v - Center)
            # Matrix: S @ T(-C)
            matrix = np.eye(4)
            matrix[:3, 3] = -center
            scale_mat = np.eye(4) * scale
            scale_mat[3, 3] = 1.0
            matrix = scale_mat @ matrix
            
            for m in meshes:
                m.apply_transform(matrix)
        # ----------------------------------------

        # --- HACK: FORCE SINGLE SPHERE ---
        # User requested simple conversion to verify pipeline
        if False:
            logger.warning("!!! HACK MODE ENABLED: CONVERTING TO SINGLE SPHERE !!!")
            # Calculate bounding sphere of normalized mesh
            all_verts = np.vstack([m.vertices for m in meshes if hasattr(m, 'vertices')])
            center = all_verts.mean(axis=0)
            # Radius is distance to furthest point
            dists = np.linalg.norm(all_verts - center, axis=1)
            radius = np.max(dists)
            
            logger.info(f"Creating AnalyticSphere3D at {center} with r={radius}")
            
            sphere = AnalyticSphere3D(
                center=center,
                radius=radius,
                ior=1.5,
                material_id=1,
                device=self.device
            )
            return CompositePrimitive([sphere])
        # ---------------------------------
        
        for i, mesh in enumerate(meshes):
            # 1. Process Material
            # Default ID to i+1
            material_id = i + 1
            
            # Check for name or metadata
            mesh_name = getattr(mesh, 'metadata', {}).get('name', f"Mesh_{i}")
            logger.info(f"Processing mesh: {mesh_name} (ID {material_id})")
            
            # 2. Choose Pipeline
            if self.use_restorer and decompose:
                # NEW: Use MeshRestorer pipeline
                logger.info(f"Restoring mesh {i} ({len(mesh.faces)} faces) using MeshRestorer...")
                restored_primitives = self.restorer.restore(mesh)
                logger.info(f"  -> Restored {len(restored_primitives)} primitives.")
                
                # Convert RestoredPrimitive to actual primitives
                sub_primitives = self._convert_restored_to_primitives(restored_primitives, material_id)
                
            else:
                # LEGACY: Use Greedy Decomposition
                logger.info(f"Decomposing mesh {i} ({len(mesh.faces)} faces) using legacy greedy method...")
                if decompose:
                    decomposition_results = greedy_decompose(mesh, tolerance=0.02)
                    logger.info(f"  -> Generated {len(decomposition_results)} parts.")
                else:
                    decomposition_results = [greedy_decompose(mesh, max_depth=0)[0]]
                    
                sub_primitives = self._convert_decomposition_to_primitives(decomposition_results, material_id)
                
            # 3. Detect CSG relationships
            if len(sub_primitives) > 1 and self.use_restorer:
                logger.info(f"Detecting CSG relationships among {len(sub_primitives)} primitives...")
                sub_primitives = self._detect_csg_relationships(sub_primitives)
                logger.info(f"  -> After CSG detection: {len(sub_primitives)} primitives")
            
            # 4. Create Compound
            if len(sub_primitives) == 1:
                primitives.append(sub_primitives[0])
            else:
                # Multiple parts - need adjacency (for legacy mode)
                if not self.use_restorer:
                    logger.info(f"Computing adjacency for {len(sub_primitives)} parts...")
                    adjacency = compute_adjacency_graph(decomposition_results)
                    compound = MaterialCompoundPrimitive(sub_primitives, adjacency)
                else:
                    # For restored primitives, we don't need adjacency graph
                    # (they are already optimally segmented)
                    compound = CompositePrimitive(sub_primitives)
                primitives.append(compound)
                
        # Return a composite of all objects
        return CompositePrimitive(primitives)
    
    def _convert_restored_to_primitives(self, restored: List[RestoredPrimitive], material_id: int) -> List[IPrimitiveAnchor]:
        """Convert RestoredPrimitive objects to actual IPrimitiveAnchor instances."""
        primitives = []
        
        for res in restored:
            prim = None
            params = res.params
            
            if res.type == 'plane':
                # For now, treat planes as very thin boxes
                # TODO: Implement AnalyticPlane3D
                normal = params['normal']
                point = params['point']
                
                # Create a thin box oriented along the plane
                # This is a placeholder - ideally we'd have a proper plane primitive
                logger.warning(f"Plane primitive detected but not yet fully implemented, using fallback")
                continue
                
            elif res.type == 'sphere':
                logger.info(f"    -> Restored: Analytic Sphere (r={params['radius']:.3f})")
                prim = AnalyticSphere3D(
                    center=params['center'], 
                    radius=params['radius'], 
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
                
            elif res.type == 'cylinder':
                logger.info(f"    -> Restored: Analytic Cylinder (r={params['radius']:.3f})")
                # Estimate height from patch bounds
                patch_points = res.patch.get_points()
                proj = np.dot(patch_points - params['center'], params['axis'])
                height = np.max(proj) - np.min(proj)
                
                prim = AnalyticCylinder3D(
                    center=params['center'],
                    axis=params['axis'],
                    radius=params['radius'],
                    height=height,
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
                
            elif res.type == 'extrusion':
                logger.info(f"    -> Restored: Analytic Extrusion (h={params['height']:.3f})")
                prim = AnalyticExtrusion3D(
                    center=params['center'],
                    axis=params['axis'],
                    height=params['height'],
                    profile_vertices=params['profile'],
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )

            elif res.type == 'cone':
                logger.info(f"    -> Restored: Analytic Cone (h={params.get('height', 0):.3f})")
                # Extract cone parameters
                apex = params.get('apex', [0, 0, 0])
                axis = params.get('axis', [0, 0, 1])
                half_angle = params.get('half_angle', np.pi/6)  # Default 30 degrees
                height = params.get('height', 1.0)
                
                prim = AnalyticCone3D(
                    apex=apex,
                    axis=axis,
                    half_angle=half_angle,
                    height=height,
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
            else:
                # Unknown type - fallback
                logger.warning(f"Unknown primitive type: {res.type}, using convex hull fallback")
                hull = res.patch.mesh.convex_hull
                v = hull.vertices.astype(np.float32)
                f = hull.faces
                n = hull.face_normals.astype(np.float32)
                prim = ConvexPolyhedronPrimitive(v, f, n, material_id=material_id, device=self.device)
                
            if prim is not None:
                primitives.append(prim)
                
        return primitives
    
    def _detect_csg_relationships(self, primitives: List[IPrimitiveAnchor]) -> List[IPrimitiveAnchor]:
        """
        Detect CSG relationships between primitives and construct CSG compounds.
        
        Heuristics:
        - Cylinder fully inside Box bounds -> Difference (hole)
        - Smaller primitive fully inside larger, different material -> Difference (cavity)
        - Overlapping same-material shapes -> Union
        
        Returns:
            List of primitives with CSG compounds replacing individual primitives.
        """
        if len(primitives) < 2:
            return primitives
        
        # Get bounds for all primitives
        bounds = []
        for p in primitives:
            b = p.get_spatial_bound()
            bounds.append((b.min_corner.cpu().numpy(), b.max_corner.cpu().numpy()))
        
        # Track which primitives have been consumed into CSG
        consumed = set()
        result = []
        
        # Check each pair
        for i in range(len(primitives)):
            if i in consumed:
                continue
            
            p_i = primitives[i]
            b_i_min, b_i_max = bounds[i]
            
            csg_compound = None
            
            for j in range(i + 1, len(primitives)):
                if j in consumed:
                    continue
                
                p_j = primitives[j]
                b_j_min, b_j_max = bounds[j]
                
                # Check if j is fully inside i (potential hole/cavity)
                j_inside_i = np.all(b_j_min >= b_i_min - 1e-6) and np.all(b_j_max <= b_i_max + 1e-6)
                
                # Check if i is fully inside j
                i_inside_j = np.all(b_i_min >= b_j_min - 1e-6) and np.all(b_i_max <= b_j_max + 1e-6)
                
                # Check material IDs
                mat_i = getattr(p_i, 'material_id_val', 0)
                mat_j = getattr(p_j, 'material_id_val', 0)
                
                # Heuristic 1: Cylinder inside Box -> Hole
                is_box_i = isinstance(p_i, AnalyticBox3D)
                is_cyl_j = isinstance(p_j, AnalyticCylinder3D)
                
                if is_box_i and is_cyl_j and j_inside_i:
                    logger.info(f"  CSG Detected: Box - Cylinder (hole)")
                    csg_compound = GeneralCSGPrimitive(p_i, p_j, CSGOperation.DIFFERENCE, device=self.device)
                    consumed.add(j)
                    break
                
                # Heuristic 2: Smaller sphere inside larger -> Cavity
                is_sphere_i = isinstance(p_i, AnalyticSphere3D)
                is_sphere_j = isinstance(p_j, AnalyticSphere3D)
                
                if is_sphere_i and is_sphere_j:
                    r_i = p_i.radius.item() if hasattr(p_i.radius, 'item') else p_i.radius
                    r_j = p_j.radius.item() if hasattr(p_j.radius, 'item') else p_j.radius
                    
                    if r_j < r_i and j_inside_i and mat_i != mat_j:
                        logger.info(f"  CSG Detected: Sphere - Sphere (cavity)")
                        csg_compound = GeneralCSGPrimitive(p_i, p_j, CSGOperation.DIFFERENCE, device=self.device)
                        consumed.add(j)
                        break
                
                # Heuristic 3: Overlapping same-material -> Union
                # Check for AABB overlap
                overlap = (np.all(b_i_min <= b_j_max) and np.all(b_j_min <= b_i_max))
                
                if overlap and mat_i == mat_j and not j_inside_i and not i_inside_j:
                    logger.info(f"  CSG Detected: Union (same material, overlapping)")
                    csg_compound = GeneralCSGPrimitive(p_i, p_j, CSGOperation.UNION, device=self.device)
                    consumed.add(j)
                    break
            
            if csg_compound is not None:
                result.append(csg_compound)
            else:
                result.append(p_i)
        
        # Add any remaining unconsumed primitives
        for i, p in enumerate(primitives):
            if i not in consumed and p not in result:
                result.append(p)
        
        return result
    
    def _convert_decomposition_to_primitives(self, decomposition_results, material_id: int) -> List[IPrimitiveAnchor]:
        """Convert legacy decomposition results to primitives."""
        sub_primitives = []
        
        for res in decomposition_results:
            prim = None
            
            if res.type == 'sphere':
                fit = res.params
                logger.info(f"    -> Part: Analytic Sphere (r={fit['radius']:.3f})")
                prim = AnalyticSphere3D(
                    center=fit['center'], 
                    radius=fit['radius'], 
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
            elif res.type == 'box':
                fit = res.params
                logger.info(f"    -> Part: Analytic Box")
                prim = AnalyticBox3D(
                    min_point=fit['min_point'],
                    max_point=fit['max_point'],
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
            elif res.type == 'cylinder':
                fit = res.params
                logger.info(f"    -> Part: Analytic Cylinder (r={fit['radius']:.3f}, h={fit['height']:.3f})")
                prim = AnalyticCylinder3D(
                    center=fit['center'],
                    axis=fit['axis'],
                    radius=fit['radius'],
                    height=fit['height'],
                    ior=1.5,
                    material_id=material_id,
                    device=self.device
                )
            else: # convex_polyhedron
                hull = res.mesh_part
                logger.info(f"    -> Part: Convex Polyhedron ({len(hull.faces)} faces)")
                
                v = hull.vertices.astype(np.float32)
                f = hull.faces
                n = hull.face_normals.astype(np.float32)
                
                prim = ConvexPolyhedronPrimitive(v, f, n, material_id=material_id, device=self.device)
            
            if prim is not None:
                sub_primitives.append(prim)
                
        return sub_primitives
