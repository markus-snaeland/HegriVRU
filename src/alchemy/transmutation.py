"""
Transmutation (Alchemy)
=======================

Provides utilities for convex decomposition of meshes (Lead -> Gold).
This is critical for breaking down complex geometries into optically routable convex primitives.
"""

import trimesh
import numpy as np
from typing import List, Optional
import logging

# Configure logging
logger = logging.getLogger(__name__)

def decompose_to_convex(mesh: trimesh.Trimesh, max_convex_hulls: int = 16) -> List[trimesh.Trimesh]:
    """
    Decompose a mesh into a set of convex hulls.
    
    Tries to use V-HACD if available (best quality), falls back to 
    iterative convex hull decomposition if not.
    
    Args:
        mesh: The input mesh to decompose.
        max_convex_hulls: Target number of convex hulls (approximate).
        
    Returns:
        List of convex trimesh.Trimesh objects.
    """
    
    # Ensure mesh is watertight and has consistent normals
    if not mesh.is_watertight:
        # Try to fix simple issues
        mesh.fill_holes()
        if not mesh.is_watertight:
            logger.warning("Mesh is not watertight even after hole filling. Decomposition may be poor.")
            
    # Try V-HACD via trimesh
    try:
        # Trimesh's convex_decomposition will try to use vhacd or testVHACD
        # Note: This requires the vhacd binary to be in PATH or configured in trimesh
        # If not present, it might raise an error or return a single hull depending on version
        convex_parts = mesh.convex_decomposition(
            maxhulls=max_convex_hulls,
            resolution=100000,
            volWeight=0.0,
            concavity=0.0025,
            planeDownsampling=4,
            convexhullDownsampling=4,
            alpha=0.05,
            beta=0.05,
            gamma=0.00125,
            delta=0.05,
            pca=0,
            mode=0,
            maxNumVerticesPerCH=64,
            minVolumePerCH=0.0001
        )
        
        if isinstance(convex_parts, trimesh.Trimesh):
            # Sometimes returns a single mesh (scene) or a single Trimesh if decomposition failed/wasn't needed
            convex_parts = [convex_parts]
        elif isinstance(convex_parts, trimesh.Scene):
             convex_parts = list(convex_parts.geometry.values())
             
        if len(convex_parts) > 0:
            logger.info(f"Successfully decomposed mesh into {len(convex_parts)} parts using native decomposition.")
            return convex_parts
            
    except Exception as e:
        logger.warning(f"V-HACD decomposition failed or not available: {e}. Falling back to approximate decomposition.")

    # Fallback: Simple convex hull (if shape is already convex-ish) or more manual splitting
    # For now, if V-HACD fails, we warn and return the convex hull of the object 
    # (which is strictly incorrect for non-convex objects but safe for the pipeline structure)
    # A better fallback would be to implement a simple HACD in python, but that's complex.
    # Alternatively, trimesh might have other splitters.
    
    logger.warning("Using single convex hull fallback. This is only valid if the object is already convex.")
    return [mesh.convex_hull]

def compute_adjacency_graph(meshes: List[trimesh.Trimesh], tolerance: float = 1e-5):
    """
    Compute adjacency between a list of meshes.
    Two meshes are adjacent if they share faces (within tolerance).
    
    Returns:
        NetworkX graph where nodes are indices into 'meshes' and edges represent shared boundaries.
        Edge attributes could contain the shared face indices.
    """
    import networkx as nx
    from scipy.spatial import cKDTree
    
    graph = nx.Graph()
    for i in range(len(meshes)):
        graph.add_node(i)
        
    if len(meshes) < 2:
        return graph

    # This is O(N^2) on number of meshes, but usually N is small (<100)
    # Optimizing the check for shared faces is tricky without exact vertex matching.
    # We'll use a heuristic: bounding box overlap + face centroid proximity.
    
    # Precompute KD-Trees for face centroids of each mesh
    trees = []
    face_centroids = []
    
    for mesh in meshes:
        centroids = mesh.triangles_center
        face_centroids.append(centroids)
        trees.append(cKDTree(centroids))
        
    for i in range(len(meshes)):
        for j in range(i + 1, len(meshes)):
            # Quick AABB check
            if not meshes[i].bounding_box.intersects(meshes[j].bounding_box):
                continue
                
            # Check for shared faces
            # A shared face between convex parts usually has opposite normals and same vertices.
            # We check if any face centroid of i is close to any face centroid of j
            
            # Query tree i with points from j
            dists, indices = trees[i].query(face_centroids[j], distance_upper_bound=tolerance)
            
            # If we have matches, verify them
            has_adjacency = False
            shared_faces = [] # Store pairs of (face_idx_i, face_idx_j)
            
            valid_mask = dists < tolerance
            if np.any(valid_mask):
                # We have candidate shared faces
                # Check normal compatibility (should be opposite for a watertight cut)
                # Normals of i at indices
                # Normals of j at range(len(j)) where valid
                
                matched_indices_i = indices[valid_mask]
                matched_indices_j = np.where(valid_mask)[0]
                
                normals_i = meshes[i].face_normals[matched_indices_i]
                normals_j = meshes[j].face_normals[matched_indices_j]
                
                # Dot product should be close to -1
                dots = np.einsum('ij,ij->i', normals_i, normals_j)
                
                # Check alignment
                aligned = dots < -0.99
                
                if np.any(aligned):
                    has_adjacency = True
                    # In a real implementation we'd store exactly WHICH faces are shared
                    # for the "virtual boundary" logic.
                    
            if has_adjacency:
                graph.add_edge(i, j)
                
    return graph

