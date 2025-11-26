"""
Restoration (Alchemy)
=====================

The "Reverse Engineering Engine" that converts discretized meshes back into
their Platonic mathematical forms.

Pipeline:
1. Segmentation: Partition mesh by curvature and hard edges
2. Identification: RANSAC fitting to determine primitive types
3. Regularization: Snap axes, quantize parameters
4. Pattern Detection: Identify arrays and symmetries
"""

import trimesh
import numpy as np
import networkx as nx
from typing import List, Dict, Any, Optional, Tuple
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
import logging

from src.alchemy.fitting import fit_best_primitive, FitResult

logger = logging.getLogger(__name__)


class SurfacePatch:
    """A contiguous region of mesh with similar curvature properties."""
    
    def __init__(self, face_indices: np.ndarray, mesh: trimesh.Trimesh):
        self.face_indices = face_indices
        self.mesh = mesh
        
        # Extract submesh
        self.vertices = mesh.vertices[mesh.faces[face_indices].flatten()]
        self.faces = mesh.faces[face_indices]
        self.normals = mesh.face_normals[face_indices]
        
        # Compute properties
        self.centroid = np.mean(self.vertices, axis=0)
        self.area = np.sum(mesh.area_faces[face_indices])
        
        # Curvature classification (to be computed)
        self.mean_curvature = None
        self.gaussian_curvature = None
        
    def get_points(self) -> np.ndarray:
        """Get unique vertices in this patch."""
        unique_verts = np.unique(self.faces.flatten())
        return self.mesh.vertices[unique_verts]
        
    def __repr__(self):
        return f"SurfacePatch({len(self.face_indices)} faces, area={self.area:.3f})"


class RestoredPrimitive:
    """A primitive that has been restored from mesh data."""
    
    def __init__(self, fit_result: FitResult, patch: SurfacePatch):
        self.type = fit_result.type
        self.params = fit_result.params
        self.error = fit_result.error
        self.aic = fit_result.aic
        self.patch = patch
        self.instance_id = None  # For pattern detection
        
    def __repr__(self):
        return f"RestoredPrimitive({self.type}, error={self.error:.4f})"


def compute_dihedral_angles(mesh: trimesh.Trimesh) -> np.ndarray:
    """
    Compute dihedral angle for each edge in the mesh.
    
    Returns:
        Array of angles in radians [0, π]
    """
    # Get face adjacency
    edges = mesh.edges_unique
    face_adjacency = mesh.face_adjacency
    
    if len(face_adjacency) == 0:
        return np.array([])
        
    # Get normals for adjacent faces
    n1 = mesh.face_normals[face_adjacency[:, 0]]
    n2 = mesh.face_normals[face_adjacency[:, 1]]
    
    # Compute angle
    cos_angle = np.clip(np.sum(n1 * n2, axis=1), -1.0, 1.0)
    angles = np.arccos(cos_angle)
    
    return angles


def segment_by_hard_edges(mesh: trimesh.Trimesh, 
                          angle_threshold: float = np.deg2rad(30)) -> List[SurfacePatch]:
    """
    Segment mesh into patches separated by hard edges (sharp creases).
    
    Args:
        mesh: Input mesh
        angle_threshold: Dihedral angle threshold for "hard edge" (radians)
        
    Returns:
        List of SurfacePatch objects
    """
    if not mesh.is_watertight:
        logger.warning("Mesh is not watertight, attempting to fix...")
        mesh.fill_holes()
        
    # Compute dihedral angles
    angles = compute_dihedral_angles(mesh)
    
    if len(angles) == 0:
        # Single patch
        return [SurfacePatch(np.arange(len(mesh.faces)), mesh)]
        
    # Identify hard edges
    hard_edges = angles > angle_threshold
    
    # Build face adjacency graph, removing hard edges
    face_adj = mesh.face_adjacency
    
    # Create graph
    G = nx.Graph()
    G.add_nodes_from(range(len(mesh.faces)))
    
    # Add edges (only soft edges)
    for i, (f1, f2) in enumerate(face_adj):
        if i < len(hard_edges) and not hard_edges[i]:
            G.add_edge(f1, f2)
            
    # Find connected components
    components = list(nx.connected_components(G))
    
    logger.info(f"Segmented mesh into {len(components)} patches by hard edges")
    
    patches = []
    for comp in components:
        face_indices = np.array(list(comp))
        if len(face_indices) > 0:
            patches.append(SurfacePatch(face_indices, mesh))
            
    return patches


def estimate_curvature(patch: SurfacePatch) -> Tuple[float, float]:
    """
    Estimate mean and Gaussian curvature for a patch.
    
    This is a simplified discrete approximation.
    
    Returns:
        (mean_curvature, gaussian_curvature)
    """
    # Use normal variation as proxy for curvature
    normals = patch.normals
    
    if len(normals) < 2:
        return 0.0, 0.0
        
    # Mean curvature: average normal variation
    normal_var = np.var(normals, axis=0)
    mean_curv = np.mean(normal_var)
    
    # Gaussian curvature: determinant of shape operator (approximated)
    # For simplicity, use product of principal curvatures proxy
    # K ≈ det(Hessian) which we approximate from normal field
    
    # Compute covariance of normals
    cov = np.cov(normals.T)
    try:
        eigenvalues = np.linalg.eigvalsh(cov)
        # Gaussian curvature proxy: product of eigenvalues
        gauss_curv = eigenvalues[0] * eigenvalues[1] if len(eigenvalues) >= 2 else 0.0
    except np.linalg.LinAlgError:
        gauss_curv = 0.0
        
    return mean_curv, gauss_curv


class MeshRestorer:
    """
    The core restoration engine.
    
    Converts a mesh into a hierarchy of analytic primitives.
    """
    
    def __init__(self, angle_threshold: float = np.deg2rad(30),
                 fit_threshold: float = 0.01,
                 min_patch_area: float = 1e-6):
        """
        Args:
            angle_threshold: Dihedral angle for hard edge detection (radians)
            fit_threshold: Distance threshold for RANSAC fitting
            min_patch_area: Minimum patch area to consider
        """
        self.angle_threshold = angle_threshold
        self.fit_threshold = fit_threshold
        self.min_patch_area = min_patch_area
        
    def restore(self, mesh: trimesh.Trimesh) -> List[RestoredPrimitive]:
        """
        Full restoration pipeline.
        
        Args:
            mesh: Input mesh
            
        Returns:
            List of RestoredPrimitive objects
        """
        logger.info(f"Restoring mesh: {len(mesh.faces)} faces, {len(mesh.vertices)} vertices")
        
        # Phase 1: Segmentation
        patches = self.segment(mesh)
        logger.info(f"Phase 1 (Segmentation): {len(patches)} patches")
        
        # Phase 2: Identification
        primitives = self.identify(patches)
        logger.info(f"Phase 2 (Identification): {len(primitives)} primitives")
        
        # Phase 3: Regularization
        primitives = self.regularize(primitives)
        logger.info(f"Phase 3 (Regularization): Complete")
        
        # Phase 4: Pattern Detection
        primitives = self.detect_patterns(primitives)
        logger.info(f"Phase 4 (Pattern Detection): Complete")
        
        return primitives
        
    def segment(self, mesh: trimesh.Trimesh) -> List[SurfacePatch]:
        """Phase 1: Segment mesh into surface patches."""
        patches = segment_by_hard_edges(mesh, self.angle_threshold)
        
        # Filter by area
        patches = [p for p in patches if p.area >= self.min_patch_area]
        
        # Estimate curvature for each patch
        for patch in patches:
            mean_curv, gauss_curv = estimate_curvature(patch)
            patch.mean_curvature = mean_curv
            patch.gaussian_curvature = gauss_curv
            
            # Classify
            if abs(gauss_curv) < 1e-3 and abs(mean_curv) < 1e-3:
                curv_type = "planar"
            elif abs(gauss_curv) < 1e-3:
                curv_type = "developable"
            elif gauss_curv > 0:
                curv_type = "synclastic"
            else:
                curv_type = "anticlastic"
                
            logger.info(f"  Patch: {patch}, curvature={curv_type}")
            
        return patches
        
    def identify(self, patches: List[SurfacePatch]) -> List[RestoredPrimitive]:
        """Phase 2: Identify primitive type for each patch."""
        primitives = []
        
        for i, patch in enumerate(patches):
            logger.info(f"Identifying patch {i+1}/{len(patches)}...")
            
            points = patch.get_points()
            
            if len(points) < 4:
                logger.warning(f"  Patch too small ({len(points)} points), skipping")
                continue
                
            # Determine candidate primitives based on curvature
            candidates = []
            
            if patch.mean_curvature is not None:
                if abs(patch.gaussian_curvature) < 1e-3 and abs(patch.mean_curvature) < 1e-3:
                    candidates = ['plane']
                elif abs(patch.gaussian_curvature) < 1e-3:
                    candidates = ['cylinder', 'cone', 'plane', 'extrusion']
                elif patch.gaussian_curvature > 0:
                    candidates = ['sphere', 'cylinder', 'plane']
                else:
                    candidates = ['plane', 'cylinder', 'cone', 'extrusion']
            else:
                # Try all
                candidates = ['plane', 'sphere', 'cylinder', 'cone', 'extrusion']
                
            # Fit best primitive
            fit_result = fit_best_primitive(points, candidates, threshold=self.fit_threshold)
            
            if fit_result is not None:
                # Filter degenerate primitives (radius too small for float32 stability)
                # Using 1e-3 (1 mm) as conservative limit to fix "Nothing Working"
                if 'radius' in fit_result.params and fit_result.params['radius'] < 1e-3:
                    logger.warning(f"  Skipping degenerate primitive (r={fit_result.params['radius']:.6f})")
                    continue
                    
                prim = RestoredPrimitive(fit_result, patch)
                primitives.append(prim)
                logger.info(f"  ✓ Identified as {fit_result.type}")
            else:
                logger.warning(f"  ✗ Failed to fit any primitive")
                
        return primitives
        
    def regularize(self, primitives: List[RestoredPrimitive]) -> List[RestoredPrimitive]:
        """Phase 3: Regularize parameters (snap axes, quantize values)."""
        
        for prim in primitives:
            params = prim.params
            
            # Axis snapping for cylinders and cones
            if 'axis' in params:
                axis = params['axis']
                
                # Check alignment with cardinal axes
                for i, cardinal in enumerate([np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])]):
                    dot = abs(np.dot(axis, cardinal))
                    if dot > 0.9998:  # ~1 degree tolerance
                        logger.info(f"  Snapping {prim.type} axis to {'XYZ'[i]}")
                        params['axis'] = cardinal * np.sign(np.dot(axis, cardinal))
                        
            # Radius quantization
            if 'radius' in params:
                r = params['radius']
                # Check for common fractions
                for target in [0.5, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0]:
                    if abs(r - target) / target < 0.001:  # 0.1% tolerance
                        logger.info(f"  Quantizing radius {r:.6f} -> {target}")
                        params['radius'] = target
                        break
                        
            # Center quantization
            if 'center' in params:
                center = params['center']
                for i in range(3):
                    c = center[i]
                    # Round to nearest 1 micron (1e-6) - Safe Default
                    rounded = np.round(c, 6)
                    if abs(c - rounded) < 1e-7:
                        center[i] = rounded
                        
        # Coaxial alignment for cylinders
        cylinders = [p for p in primitives if p.type == 'cylinder']
        
        if len(cylinders) > 1:
            # Cluster by axis direction
            axes = np.array([p.params['axis'] for p in cylinders])
            
            # Use DBSCAN to find groups with similar axes
            # Distance metric: 1 - |dot product|
            from sklearn.metrics.pairwise import cosine_similarity
            sim_matrix = np.abs(cosine_similarity(axes))
            dist_matrix = np.maximum(0.0, 1.0 - sim_matrix)
            
            # Cluster
            clustering = DBSCAN(eps=0.01, min_samples=2, metric='precomputed').fit(dist_matrix)
            
            for label in set(clustering.labels_):
                if label == -1:
                    continue
                    
                group_idx = np.where(clustering.labels_ == label)[0]
                if len(group_idx) > 1:
                    # Average the axes
                    group_axes = axes[group_idx]
                    mean_axis = np.mean(group_axes, axis=0)
                    mean_axis = mean_axis / (np.linalg.norm(mean_axis) + 1e-10)
                    
                    logger.info(f"  Aligning {len(group_idx)} coaxial cylinders")
                    
                    for idx in group_idx:
                        cylinders[idx].params['axis'] = mean_axis
                        
        return primitives
        
    def detect_patterns(self, primitives: List[RestoredPrimitive]) -> List[RestoredPrimitive]:
        """Phase 4: Detect repeating patterns (arrays, grids, symmetries)."""
        
        # Group by type and parameters
        groups = {}
        
        for prim in primitives:
            # Create a signature based on type and shape parameters
            sig_parts = [prim.type]
            
            if 'radius' in prim.params:
                sig_parts.append(f"r={prim.params['radius']:.3f}")
            if 'half_angle' in prim.params:
                sig_parts.append(f"a={prim.params['half_angle']:.3f}")
                
            signature = "_".join(sig_parts)
            
            if signature not in groups:
                groups[signature] = []
            groups[signature].append(prim)
            
        # Analyze each group for patterns
        for sig, group in groups.items():
            if len(group) < 3:
                continue  # Need at least 3 for pattern
                
            logger.info(f"Analyzing pattern group: {sig} ({len(group)} instances)")
            
            # Extract centers
            centers = []
            for prim in group:
                if 'center' in prim.params:
                    centers.append(prim.params['center'])
                elif 'point' in prim.params:
                    centers.append(prim.params['point'])
                elif 'apex' in prim.params:
                    centers.append(prim.params['apex'])
                else:
                    centers.append(prim.patch.centroid)
                    
            centers = np.array(centers)
            
            # Check for linear array
            if len(centers) >= 3:
                pattern_type = self._detect_linear_array(centers)
                if pattern_type:
                    logger.info(f"  ✓ Detected {pattern_type}")
                    # Mark instances (for future AnalyticPattern3D creation)
                    for i, prim in enumerate(group):
                        prim.instance_id = f"{sig}_instance_{i}"
                        
        return primitives
        
    def _detect_linear_array(self, centers: np.ndarray) -> Optional[str]:
        """
        Detect if centers form a linear array.
        
        Returns pattern type string or None.
        """
        if len(centers) < 3:
            return None
            
        # Fit line using PCA
        centroid = np.mean(centers, axis=0)
        centered = centers - centroid
        
        try:
            _, s, Vt = np.linalg.svd(centered)
            
            # Check if points are collinear (first singular value >> others)
            if s[0] > 10 * s[1]:
                # Check spacing
                direction = Vt[0]
                projections = np.dot(centered, direction)
                projections_sorted = np.sort(projections)
                spacings = np.diff(projections_sorted)
                
                # Check if spacings are uniform
                mean_spacing = np.mean(spacings)
                spacing_var = np.var(spacings)
                
                if spacing_var / (mean_spacing**2 + 1e-10) < 0.01:  # 1% variation
                    return f"linear_array (n={len(centers)}, spacing={mean_spacing:.3f})"
                    
        except np.linalg.LinAlgError:
            pass
            
        return None

