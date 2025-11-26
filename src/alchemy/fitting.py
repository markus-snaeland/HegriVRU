"""
Fitting (Alchemy)
=================

Robust geometric primitive fitting using RANSAC (Random Sample Consensus).

This module provides least-squares solvers for analytic primitives and wraps
them in RANSAC for robustness against noise and outliers.

Supported Primitives:
- Plane: Ax + By + Cz + D = 0
- Sphere: (x-x₀)² + (y-y₀)² + (z-z₀)² = R²
- Cylinder: Distance to axis = R
- Cone: Distance to axis scales linearly with height
- Extrusion: 2D Polygonal profile extruded along axis
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List, Union
from scipy.optimize import least_squares
from scipy.linalg import svd
import logging

logger = logging.getLogger(__name__)


class FitResult:
    """Result of a primitive fitting operation."""
    
    def __init__(self, primitive_type: str, params: Dict[str, Any], 
                 inlier_mask: np.ndarray, error: float, aic: float):
        self.type = primitive_type
        self.params = params
        self.inlier_mask = inlier_mask
        self.error = error  # RMS error
        self.aic = aic  # Akaike Information Criterion
        self.n_inliers = np.sum(inlier_mask)
        
    def __repr__(self):
        return (f"FitResult({self.type}, error={self.error:.4f}, "
                f"inliers={self.n_inliers}, AIC={self.aic:.2f})")


def compute_aic(n_points: int, n_params: int, rss: float) -> float:
    """
    Compute Akaike Information Criterion.
    
    AIC = 2k + n*ln(RSS/n)
    
    Lower AIC is better. Penalizes complex models.
    """
    if rss <= 0 or n_points <= n_params:
        return float('inf')
    return 2 * n_params + n_points * np.log(rss / n_points)


# ============================================================================
# PLANE FITTING
# ============================================================================

def fit_plane(points: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Fit a plane to 3D points using SVD (PCA).
    
    Plane equation: n·(x - p) = 0
    where n is the normal and p is a point on the plane.
    
    Args:
        points: [N, 3] array of 3D points
        
    Returns:
        Dictionary with 'normal' [3] and 'point' [3], or None if failed.
    """
    if len(points) < 3:
        return None
        
    # Center the points
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    
    # SVD: The normal is the right singular vector with smallest singular value
    try:
        _, _, Vt = svd(centered)
        normal = Vt[-1]  # Last row of V^T
        
        # Ensure consistent orientation (point upward if possible)
        if normal[2] < 0:
            normal = -normal
            
        return {
            'normal': normal,
            'point': centroid,
            'd': -np.dot(normal, centroid)  # For Ax+By+Cz+D=0
        }
    except np.linalg.LinAlgError:
        return None


def plane_distance(points: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    """
    Compute signed distance from points to plane.
    
    Args:
        points: [N, 3]
        normal: [3] unit normal
        d: plane offset
        
    Returns:
        [N] distances
    """
    return np.abs(np.dot(points, normal) + d)


# ============================================================================
# SPHERE FITTING
# ============================================================================

def fit_sphere(points: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Fit a sphere to 3D points using linear least squares.
    
    Sphere equation: (x-x₀)² + (y-y₀)² + (z-z₀)² = R²
    Rearranged: x² + y² + z² + Ax + By + Cz + D = 0
    where x₀ = -A/2, y₀ = -B/2, z₀ = -C/2, R² = (A²+B²+C²)/4 - D
    
    Args:
        points: [N, 3] array of 3D points
        
    Returns:
        Dictionary with 'center' [3] and 'radius' float, or None if failed.
    """
    if len(points) < 4:
        return None
        
    # Build linear system
    # [x y z 1] · [A B C D]^T = -(x² + y² + z²)
    X = np.column_stack([points, np.ones(len(points))])
    y = -np.sum(points**2, axis=1)
    
    try:
        # Solve least squares
        coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        
        A, B, C, D = coeffs
        center = np.array([-A/2, -B/2, -C/2])
        radius_sq = (A**2 + B**2 + C**2) / 4 - D
        
        if radius_sq <= 0:
            return None
            
        radius = np.sqrt(radius_sq)
        
        return {
            'center': center,
            'radius': radius
        }
    except np.linalg.LinAlgError:
        return None


def sphere_distance(points: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """
    Compute distance from points to sphere surface.
    
    Args:
        points: [N, 3]
        center: [3]
        radius: float
        
    Returns:
        [N] distances
    """
    radial_dist = np.linalg.norm(points - center, axis=1)
    return np.abs(radial_dist - radius)


# ============================================================================
# CYLINDER FITTING
# ============================================================================

def fit_cylinder(points: np.ndarray, axis_hint: Optional[np.ndarray] = None, fast_mode: bool = False) -> Optional[Dict[str, Any]]:
    """
    Fit a cylinder to 3D points using non-linear optimization.
    
    Cylinder: Distance from point to axis = R
    
    Args:
        points: [N, 3] array of 3D points
        axis_hint: Optional [3] initial guess for axis direction
        fast_mode: If True, use looser tolerances for speed
        
    Returns:
        Dictionary with 'center' [3], 'axis' [3], 'radius' float, or None if failed.
    """
    if len(points) < 6:
        return None
        
    # Initial guess: PCA to find dominant axis
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    
    try:
        _, s, Vt = svd(centered)
        axis_init = Vt[0] if axis_hint is None else axis_hint  # First principal component
        
        # Ensure unit vector
        axis_init = axis_init / (np.linalg.norm(axis_init) + 1e-10)
        
        # Project points onto plane perpendicular to axis to estimate radius
        proj = centered - np.outer(np.dot(centered, axis_init), axis_init)
        radius_init = np.mean(np.linalg.norm(proj, axis=1))
        
        # Parameterization: [cx, cy, cz, ax, ay, az, r]
        # Constraint: ||axis|| = 1 (we'll normalize in residual function)
        x0 = np.concatenate([centroid, axis_init, [radius_init]])
        
        def residuals(x):
            c = x[:3]
            a = x[3:6]
            a = a / (np.linalg.norm(a) + 1e-10)  # Normalize
            r = x[6]
            
            # Distance from each point to axis
            vec = points - c
            proj_along_axis = np.dot(vec, a)[:, None] * a[None, :]
            radial_vec = vec - proj_along_axis
            radial_dist = np.linalg.norm(radial_vec, axis=1)
            
            return radial_dist - r
        
        # Speed optimization
        if fast_mode:
            # Fewer iterations, lower precision for RANSAC trial
            result = least_squares(residuals, x0, loss='linear', ftol=1e-3, xtol=1e-3, max_nfev=20)
        else:
            # High precision for final fit
            result = least_squares(residuals, x0, loss='soft_l1', f_scale=0.1)
        
        if not result.success:
            return None
            
        c = result.x[:3]
        a = result.x[3:6]
        a = a / (np.linalg.norm(a) + 1e-10)
        r = result.x[6]
        
        if r <= 0:
            return None
            
        return {
            'center': c,
            'axis': a,
            'radius': r
        }
    except (np.linalg.LinAlgError, ValueError):
        return None


def cylinder_distance(points: np.ndarray, center: np.ndarray, 
                     axis: np.ndarray, radius: float) -> np.ndarray:
    """
    Compute distance from points to cylinder surface.
    
    Args:
        points: [N, 3]
        center: [3] point on axis
        axis: [3] unit direction
        radius: float
        
    Returns:
        [N] distances
    """
    vec = points - center
    proj_along_axis = np.dot(vec, axis)[:, None] * axis[None, :]
    radial_vec = vec - proj_along_axis
    radial_dist = np.linalg.norm(radial_vec, axis=1)
    return np.abs(radial_dist - radius)


# ============================================================================
# CONE FITTING
# ============================================================================

def fit_cone(points: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Fit a cone to 3D points.
    
    Cone: Distance to axis = R₀ + α·h
    where h is the height along axis, α is the half-angle tangent.
    
    Args:
        points: [N, 3] array of 3D points
        
    Returns:
        Dictionary with 'apex' [3], 'axis' [3], 'half_angle' float (radians), or None.
    """
    if len(points) < 7:
        return None
        
    # Initial guess: Use PCA for axis
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    
    try:
        _, s, Vt = svd(centered)
        axis_init = Vt[0]
        axis_init = axis_init / (np.linalg.norm(axis_init) + 1e-10)
        
        # Estimate apex and angle
        heights = np.dot(centered, axis_init)
        proj = centered - heights[:, None] * axis_init[None, :]
        radii = np.linalg.norm(proj, axis=1)
        
        # Linear fit: r = α·h + r₀
        if len(heights) > 0:
            poly = np.polyfit(heights, radii, 1)
            alpha = poly[0]  # slope
            r0 = poly[1]     # intercept
            
            # Apex is where r=0: h_apex = -r₀/α
            if abs(alpha) > 1e-6:
                h_apex = -r0 / alpha
                apex = centroid + h_apex * axis_init
            else:
                apex = centroid
                
            half_angle = np.arctan(abs(alpha))
            
            return {
                'apex': apex,
                'axis': axis_init,
                'half_angle': half_angle,
                'alpha': alpha
            }
    except (np.linalg.LinAlgError, ValueError):
        pass
        
    return None


def cone_distance(points: np.ndarray, apex: np.ndarray, 
                 axis: np.ndarray, alpha: float) -> np.ndarray:
    """
    Compute distance from points to cone surface.
    
    Args:
        points: [N, 3]
        apex: [3] cone apex
        axis: [3] unit direction
        alpha: tangent of half-angle
        
    Returns:
        [N] distances
    """
    vec = points - apex
    h = np.dot(vec, axis)
    proj = h[:, None] * axis[None, :]
    radial_vec = vec - proj
    radial_dist = np.linalg.norm(radial_vec, axis=1)
    
    expected_r = alpha * h
    return np.abs(radial_dist - expected_r)


# ============================================================================
# EXTRUSION FITTING (Profile Extraction)
# ============================================================================

def fit_profile_polygon(points_2d: np.ndarray) -> Optional[np.ndarray]:
    """
    Fit a polygonal profile to 2D points.
    Sorts points by angle around centroid.
    
    Args:
        points_2d: [N, 2] points projected to 2D plane
        
    Returns:
        [M, 2] array of ordered vertices
    """
    if len(points_2d) < 3:
        return None
        
    try:
        # Order points by angle around centroid
        centroid = np.mean(points_2d, axis=0)
        centered = points_2d - centroid
        angles = np.arctan2(centered[:, 1], centered[:, 0])
        sorted_idx = np.argsort(angles)
        points_sorted = points_2d[sorted_idx]
        
        # Optional: Simplify polygon? 
        # For now, return the full dense polygon for "Infinite Resolution"
        # of the original mesh.
        
        return points_sorted
        
    except Exception as e:
        logger.warning(f"fit_profile_polygon failed: {e}")
        return None

def is_profile_circular(points_2d: np.ndarray, tolerance: float = 0.05) -> Tuple[bool, float, np.ndarray]:
    """
    Check if 2D points form a circle.
    
    Returns:
        (is_circular, radius, center)
    """
    if len(points_2d) < 4:
        return False, 0.0, np.zeros(2)
        
    # Fit circle
    def calc_R(xc, yc):
        return np.sqrt((points_2d[:,0]-xc)**2 + (points_2d[:,1]-yc)**2)

    def f_2(c):
        Ri = calc_R(*c)
        return Ri - Ri.mean()

    center_estimate = np.mean(points_2d, axis=0)
    try:
        center_ls, ier = least_squares(f_2, center_estimate).x, 1
        
        Ri = calc_R(*center_ls)
        R = Ri.mean()
        resid = np.sum((Ri - R)**2)
        
        # Normalize error by radius
        rel_error = np.sqrt(resid / len(points_2d)) / (R + 1e-8)
        
        return rel_error < tolerance, R, center_ls
    except Exception:
        return False, 0.0, np.zeros(2)

def fit_extrusion(points: np.ndarray, axis_hint: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
    """
    Fit a general extrusion (prism/cylinder).
    
    Args:
        points: [N, 3]
        
    Returns:
        Dict with 'axis', 'center', 'height', 'profile', 'is_circular', 'radius'
    """
    if len(points) < 10:
        return None
        
    # 1. Find dominant axis (PCA)
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    U, S, Vt = np.linalg.svd(centered)
    axis = Vt[0] # Major axis of variation (assuming long extrusion)
    
    # If axis_hint given, use it
    if axis_hint is not None:
        axis = axis_hint
        
    # 2. Project points to 2D plane orthogonal to axis
    # Construct basis
    if abs(axis[2]) < 0.9:
        u_vec = np.cross(axis, [0,0,1])
    else:
        u_vec = np.cross(axis, [1,0,0])
    u_vec /= np.linalg.norm(u_vec)
    v_vec = np.cross(axis, u_vec)
    
    # Projections
    u_coords = np.dot(centered, u_vec)
    v_coords = np.dot(centered, v_vec)
    h_coords = np.dot(centered, axis)
    
    points_2d = np.column_stack([u_coords, v_coords])
    
    # 3. Check circularity
    is_circ, radius, center_2d = is_profile_circular(points_2d, tolerance=0.05)
    
    if is_circ:
        # Re-center
        new_center_3d = centroid + center_2d[0]*u_vec + center_2d[1]*v_vec
        
        height = np.max(h_coords) - np.min(h_coords)
        
        return {
            'type': 'extrusion',
            'subtype': 'cylinder',
            'axis': axis,
            'center': new_center_3d,
            'radius': radius,
            'height': height,
            'profile': None # Not needed for cylinder
        }
        
    # 4. If not circular, fit profile (polygon)
    profile = fit_profile_polygon(points_2d)
    if profile is None:
        return None
        
    height = np.max(h_coords) - np.min(h_coords)
    
    return {
        'type': 'extrusion',
        'subtype': 'general',
        'axis': axis,
        'center': centroid,
        'height': height,
        'profile': profile
    }

# ============================================================================
# RANSAC WRAPPER
# ============================================================================

def ransac_fit(points: np.ndarray, primitive_type: str, 
               threshold: float = 0.01, max_iterations: int = 100,
               min_inlier_ratio: float = 0.7) -> Optional[FitResult]:
    """
    Robust primitive fitting using RANSAC.
    
    Args:
        points: [N, 3] array of 3D points
        primitive_type: 'plane', 'sphere', 'cylinder', 'cone', 'extrusion'
        threshold: Distance threshold for inliers (in model units)
        max_iterations: Maximum RANSAC iterations (default reduced to 100 for speed)
        min_inlier_ratio: Minimum fraction of inliers to accept fit
        
    Returns:
        FitResult or None if fitting failed
    """
    if len(points) < 4:
        return None
        
    if primitive_type == 'extrusion':
        # Special case: Extrusion fitting is holistic (PCA-based), not RANSAC
        res = fit_extrusion(points)
        if res:
            # Dummy inliers (all points)
            inliers = np.ones(len(points), dtype=bool)
            
            # Check type
            if res['subtype'] == 'cylinder':
                # Convert to cylinder result
                return FitResult('cylinder', res, inliers, 0.01, -100.0)
            else:
                return FitResult('extrusion', res, inliers, 0.01, -50.0) # Higher AIC penalty
        return None

    # Select fitting function and distance function
    fit_funcs = {
        'plane': (fit_plane, plane_distance, 3, 4),
        'sphere': (fit_sphere, sphere_distance, 4, 4),
        'cylinder': (fit_cylinder, cylinder_distance, 6, 7),
        'cone': (fit_cone, cone_distance, 7, 7)
    }
    
    if primitive_type not in fit_funcs:
        logger.error(f"Unknown primitive type: {primitive_type}")
        return None
        
    fit_func_base, dist_func, min_samples, n_params = fit_funcs[primitive_type]
    
    # Wrapper to pass fast_mode if supported
    if primitive_type in ['cylinder', 'cone']:
        def fit_func(p, fast=False):
            # Inspect signature or just try/except? Known modification:
            if primitive_type == 'cylinder':
                return fit_cylinder(p, fast_mode=fast)
            return fit_cone(p) # Cone not yet optimized
    else:
        def fit_func(p, fast=False):
            return fit_func_base(p)
    
    if len(points) < min_samples:
        return None
        
    best_fit = None
    best_inliers = None
    best_error = float('inf')
    best_inlier_count = 0
    
    n_points = len(points)
    
    # Adaptive RANSAC
    # N = log(1-p) / log(1 - w^s)
    # p = probability of success (0.99)
    # w = inlier ratio
    # s = sample size
    
    for iteration in range(max_iterations):
        # Sample minimum set
        sample_idx = np.random.choice(n_points, min_samples, replace=False)
        sample = points[sample_idx]
        
        # Fit model to sample (Fast Mode)
        params = fit_func(sample, fast=True)
        if params is None:
            continue
            
        # Compute distances for all points
        if primitive_type == 'plane':
            distances = plane_distance(points, params['normal'], params['d'])
        elif primitive_type == 'sphere':
            distances = sphere_distance(points, params['center'], params['radius'])
        elif primitive_type == 'cylinder':
            distances = cylinder_distance(points, params['center'], params['axis'], params['radius'])
        elif primitive_type == 'cone':
            distances = cone_distance(points, params['apex'], params['axis'], params['alpha'])
        else:
            continue
            
        # Identify inliers
        inlier_mask = distances < threshold
        n_inliers = np.sum(inlier_mask)
        
        if n_inliers < min_samples:
            continue
            
        # Update best if better count
        # We prioritize inlier count first, then error
        if n_inliers > best_inlier_count:
            best_inlier_count = n_inliers
            best_inliers = inlier_mask
            
            # Optimization: Early exit if we found a very good fit (e.g. 99% inliers)
            if n_inliers > n_points * 0.99:
                break
            
    # Check if we found anything valid
    if best_inliers is None or best_inlier_count < n_points * min_inlier_ratio:
        return None
        
    # --- REFIT ONCE AT THE END ---
    # Refit using all best inliers (High Precision)
    inlier_points = points[best_inliers]
    refined_params = fit_func(inlier_points, fast=False)
    
    if refined_params is None:
        return None
        
    # Recompute distances with refined model to get final stats
    if primitive_type == 'plane':
        distances = plane_distance(points, refined_params['normal'], refined_params['d'])
    elif primitive_type == 'sphere':
        distances = sphere_distance(points, refined_params['center'], refined_params['radius'])
    elif primitive_type == 'cylinder':
        distances = cylinder_distance(points, refined_params['center'], 
                                    refined_params['axis'], refined_params['radius'])
    elif primitive_type == 'cone':
        distances = cone_distance(points, refined_params['apex'], 
                                refined_params['axis'], refined_params['alpha'])
        
    final_inlier_mask = distances < threshold
    
    # Compute error (RMS of inliers)
    inlier_distances = distances[final_inlier_mask]
    if len(inlier_distances) == 0:
        return None
        
    rms_error = np.sqrt(np.mean(inlier_distances**2))
    
    # Compute AIC
    rss = np.sum(inlier_distances**2)
    aic = compute_aic(n_points, n_params, rss)
    
    return FitResult(primitive_type, refined_params, final_inlier_mask, rms_error, aic)


def fit_best_primitive(points: np.ndarray, candidates: List[str] = None,
                       threshold: float = 0.01) -> Optional[FitResult]:
    """
    Try fitting multiple primitive types and select the best by AIC.
    
    Args:
        points: [N, 3] array of 3D points
        candidates: List of primitive types to try (default: all)
        threshold: Distance threshold for RANSAC
        
    Returns:
        Best FitResult or None
    """
    if candidates is None:
        candidates = ['plane', 'sphere', 'cylinder', 'cone', 'extrusion']
        
    results = []
    
    for prim_type in candidates:
        result = ransac_fit(points, prim_type, threshold=threshold)
        if result is not None:
            results.append(result)
            logger.info(f"  Candidate {prim_type}: {result}")
            
    if not results:
        return None
        
    # Select by lowest AIC (best trade-off between fit and complexity)
    best = min(results, key=lambda r: r.aic)
    logger.info(f"  Selected: {best.type} (AIC={best.aic:.2f})")
    
    return best
