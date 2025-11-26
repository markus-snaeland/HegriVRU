"""
Transmutation (Alchemy)
=======================

Provides utilities for decomposing complex meshes into a hierarchy of 
Analytic Primitives (Gold/Diamond) and Convex Polyhedra (Lead).

Strategy: Greedy Recursive Decomposition
1. Attempt to fit exact analytic primitive to current volume.
2. If fit is good -> Use it.
3. If fit is bad -> Split volume (Spatial Split) and recurse.
4. If max depth reached -> Fallback to Convex Polyhedron.
"""

import trimesh
import numpy as np
import torch
from typing import List, Optional, Tuple, Union, Dict, Any
import logging

# Configure logging
logger = logging.getLogger(__name__)

# Data structure to hold the decomposition result tree/list
class TransmutationResult:
    def __init__(self, primitive_type: str, params: Dict[str, Any], mesh_part: trimesh.Trimesh = None):
        self.type = primitive_type
        self.params = params
        self.mesh_part = mesh_part # Kept only for adjacency graph computation, not for physics!

def greedy_decompose(mesh: trimesh.Trimesh, depth: int = 0, max_depth: int = 4, tolerance: float = 0.02) -> List[TransmutationResult]:
    """
    Recursively decompose mesh into analytic primitives or convex hulls.
    
    Args:
        mesh: Input mesh volume.
        depth: Current recursion depth.
        max_depth: Maximum split depth.
        tolerance: Relative error tolerance for analytic fitting (2%).
        
    Returns:
        List of TransmutationResult objects.
    """
    # 0. Cleanup
    if not mesh.is_watertight:
        mesh.fill_holes()
    
    # 1. Attempt Analytic Fit
    fit = fit_analytic_primitive(mesh, tolerance=tolerance)
    
    if fit:
        logger.info(f"Depth {depth}: Fitted {fit['type']}")
        return [TransmutationResult(fit['type'], fit, mesh)]
        
    # 2. Check Termination
    if depth >= max_depth or len(mesh.faces) < 12:
        # Fallback to Convex Hull
        # Note: We use the convex hull of the mesh part
        hull = mesh.convex_hull
        logger.info(f"Depth {depth}: Fallback to Convex Polyhedron ({len(hull.faces)} faces)")
        return [TransmutationResult('convex_polyhedron', {}, hull)]
        
    # 3. Spatial Split
    try:
        # Split along major axis
        bbox = mesh.bounding_box.bounds
        dims = bbox[1] - bbox[0]
        axis = np.argmax(dims)
        
        normal = np.zeros(3)
        normal[axis] = 1.0
        origin = mesh.centroid
        
        pos = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=normal, plane_origin=origin, cap=True)
        neg = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=-normal, plane_origin=origin, cap=True)
        
        if pos is None or neg is None or len(pos.faces) == 0 or len(neg.faces) == 0:
            # Split failed, fallback
            hull = mesh.convex_hull
            return [TransmutationResult('convex_polyhedron', {}, hull)]
            
        # Recurse
        results = []
        results.extend(greedy_decompose(pos, depth+1, max_depth, tolerance))
        results.extend(greedy_decompose(neg, depth+1, max_depth, tolerance))
        
        return results
        
    except Exception as e:
        logger.warning(f"Split failed at depth {depth}: {e}")
        hull = mesh.convex_hull
        return [TransmutationResult('convex_polyhedron', {}, hull)]

def compute_adjacency_graph(results: List[TransmutationResult], tolerance: float = 1e-5):
    """
    Compute adjacency between the MESH PARTS of the transmutation results.
    """
    import networkx as nx
    from scipy.spatial import cKDTree
    
    meshes = [r.mesh_part for r in results]
    
    graph = nx.Graph()
    for i in range(len(meshes)):
        graph.add_node(i)
        
    if len(meshes) < 2:
        return graph

    trees = []
    face_centroids = []
    
    for mesh in meshes:
        if mesh is None: 
            # Should not happen given our logic, but safety check
            centroids = np.array([[0,0,0]])
        else:
            centroids = mesh.triangles_center
        face_centroids.append(centroids)
        trees.append(cKDTree(centroids))
        
    for i in range(len(meshes)):
        for j in range(i + 1, len(meshes)):
            m1, m2 = meshes[i], meshes[j]
            if m1 is None or m2 is None: continue
            
            if not m1.bounding_box.intersects(m2.bounding_box):
                continue
            
            dists, indices = trees[i].query(face_centroids[j], distance_upper_bound=tolerance)
            
            has_adjacency = False
            valid_mask = dists < tolerance
            if np.any(valid_mask):
                matched_indices_i = indices[valid_mask]
                matched_indices_j = np.where(valid_mask)[0]
                
                normals_i = m1.face_normals[matched_indices_i]
                normals_j = m2.face_normals[matched_indices_j]
                
                dots = np.einsum('ij,ij->i', normals_i, normals_j)
                aligned = dots < -0.99
                
                if np.any(aligned):
                    has_adjacency = True
                    
            if has_adjacency:
                graph.add_edge(i, j)
                
    return graph

def fit_analytic_primitive(mesh: trimesh.Trimesh, tolerance: float = 0.02) -> Optional[Dict[str, Any]]:
    """
    Attempt to fit an exact analytic primitive to the mesh.
    
    Checks for:
    1. Sphere
    2. AABB (Box)
    3. Cylinder
    
    Args:
        mesh: Input mesh
        tolerance: Relative tolerance for fitting
        
    Returns:
        Dictionary with 'type' and parameters if fit succeeds, else None.
    """
    # 1. Fit Sphere
    try:
        center = mesh.bounding_sphere.primitive.center
        radius = mesh.bounding_sphere.primitive.radius
        verts = mesh.vertices
        dists = np.linalg.norm(verts - center, axis=1)
        max_dev = np.max(np.abs(dists - radius))
        if max_dev < tolerance * radius:
            return {'type': 'sphere', 'center': center, 'radius': radius}
    except Exception:
        pass
        
    # 2. Fit Axis-Aligned Box (AABB)
    try:
        bbox = mesh.bounding_box
        mesh_vol = mesh.volume
        bbox_vol = bbox.volume
        
        # Volume check usually sufficient for convex hulls
        if abs(mesh_vol - bbox_vol) / bbox_vol < tolerance:
             return {'type': 'box', 'min_point': bbox.bounds[0], 'max_point': bbox.bounds[1]}
    except Exception:
        pass
        
    # 3. Fit Cylinder (Axis-Aligned)
    try:
        verts = mesh.vertices
        for axis_idx in range(3):
            ortho_indices = [i for i in range(3) if i != axis_idx]
            ortho_coords = verts[:, ortho_indices]
            center_2d = np.mean(ortho_coords, axis=0)
            radii = np.linalg.norm(ortho_coords - center_2d, axis=1)
            avg_radius = np.mean(radii)
            max_r_dev = np.max(np.abs(radii - avg_radius))
            
            if max_r_dev < tolerance * avg_radius:
                axis_coords = verts[:, axis_idx]
                min_h, max_h = np.min(axis_coords), np.max(axis_coords)
                height = max_h - min_h
                
                center_3d = np.zeros(3)
                center_3d[ortho_indices] = center_2d
                center_3d[axis_idx] = (min_h + max_h) / 2.0
                
                axis_vec = np.zeros(3)
                axis_vec[axis_idx] = 1.0
                
                return {
                    'type': 'cylinder',
                    'center': center_3d,
                    'axis': axis_vec,
                    'radius': avg_radius,
                    'height': height
                }
    except Exception:
        pass
        
    return None
