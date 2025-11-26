"""
CSG Scene Builder
=================

A fluent API for building CSG scenes programmatically.
Provides a convenient interface for creating complex CSG hierarchies.
"""

import torch
from typing import Optional, Dict, List, Union

from src.core.contracts import IPrimitiveAnchor
from src.primitives.analytic_3d import AnalyticSphere3D, AnalyticBox3D, AnalyticCylinder3D, AnalyticCone3D
from src.primitives.general_csg import GeneralCSGPrimitive
from src.primitives.csg_core import CSGOperation
from src.primitives.composite import CompositePrimitive
from manifold_engine.core.data_structures import AABB


class CSGSceneBuilder:
    """
    Fluent builder for constructing CSG scenes.
    
    Example usage:
        builder = CSGSceneBuilder(device)
        scene = (builder
            .add_sphere("lens", [0,0,0], 1.0, ior=1.5)
            .add_box("mount", [-2,-1,-1], [0,1,1], ior=1.5)
            .difference("lens_with_mount", "lens", "mount")
            .build())
    """
    
    def __init__(self, device: Optional[torch.device] = None):
        """
        Initialize the builder.
        
        Args:
            device: Torch device for primitives. Defaults to CPU.
        """
        self.device = device or torch.device('cpu')
        self.primitives: Dict[str, IPrimitiveAnchor] = {}
        self._root_name: Optional[str] = None
    
    def add_sphere(
        self,
        name: str,
        center: Union[List[float], torch.Tensor],
        radius: float,
        ior: float = 1.5,
        material_id: int = 0
    ) -> 'CSGSceneBuilder':
        """
        Add a sphere primitive.
        
        Args:
            name: Unique name for this primitive
            center: [x, y, z] center position
            radius: Sphere radius
            ior: Index of refraction
            material_id: Material identifier
            
        Returns:
            self for chaining
        """
        self.primitives[name] = AnalyticSphere3D(
            center=center,
            radius=radius,
            ior=ior,
            material_id=material_id,
            device=self.device
        )
        self._root_name = name
        return self
    
    def add_box(
        self,
        name: str,
        min_corner: Union[List[float], torch.Tensor],
        max_corner: Union[List[float], torch.Tensor],
        ior: float = 1.5,
        material_id: int = 0
    ) -> 'CSGSceneBuilder':
        """
        Add a box primitive.
        
        Args:
            name: Unique name for this primitive
            min_corner: [x, y, z] minimum corner
            max_corner: [x, y, z] maximum corner
            ior: Index of refraction
            material_id: Material identifier
            
        Returns:
            self for chaining
        """
        self.primitives[name] = AnalyticBox3D(
            min_point=min_corner,
            max_point=max_corner,
            ior=ior,
            material_id=material_id,
            device=self.device
        )
        self._root_name = name
        return self
    
    def add_cylinder(
        self,
        name: str,
        center: Union[List[float], torch.Tensor],
        axis: Union[List[float], torch.Tensor],
        radius: float,
        height: float,
        ior: float = 1.5,
        material_id: int = 0
    ) -> 'CSGSceneBuilder':
        """
        Add a cylinder primitive.
        
        Args:
            name: Unique name for this primitive
            center: [x, y, z] center of cylinder axis
            axis: [x, y, z] axis direction (will be normalized)
            radius: Cylinder radius
            height: Cylinder height
            ior: Index of refraction
            material_id: Material identifier
            
        Returns:
            self for chaining
        """
        self.primitives[name] = AnalyticCylinder3D(
            center=center,
            axis=axis,
            radius=radius,
            height=height,
            ior=ior,
            material_id=material_id,
            device=self.device
        )
        self._root_name = name
        return self
    
    def add_cone(
        self,
        name: str,
        apex: Union[List[float], torch.Tensor],
        axis: Union[List[float], torch.Tensor],
        half_angle: float,
        height: float,
        ior: float = 1.5,
        material_id: int = 0
    ) -> 'CSGSceneBuilder':
        """
        Add a cone primitive.
        
        Args:
            name: Unique name for this primitive
            apex: [x, y, z] cone apex position
            axis: [x, y, z] axis from apex to base
            half_angle: Half-angle in radians
            height: Cone height
            ior: Index of refraction
            material_id: Material identifier
            
        Returns:
            self for chaining
        """
        self.primitives[name] = AnalyticCone3D(
            apex=apex,
            axis=axis,
            half_angle=half_angle,
            height=height,
            ior=ior,
            material_id=material_id,
            device=self.device
        )
        self._root_name = name
        return self
    
    def add_primitive(self, name: str, primitive: IPrimitiveAnchor) -> 'CSGSceneBuilder':
        """
        Add an existing primitive.
        
        Args:
            name: Unique name for this primitive
            primitive: Any IPrimitiveAnchor implementation
            
        Returns:
            self for chaining
        """
        self.primitives[name] = primitive
        self._root_name = name
        return self
    
    def union(self, name: str, left_name: str, right_name: str) -> 'CSGSceneBuilder':
        """
        Create a union of two primitives (A + B).
        
        Args:
            name: Name for the resulting CSG primitive
            left_name: Name of left operand
            right_name: Name of right operand
            
        Returns:
            self for chaining
        """
        left = self.primitives[left_name]
        right = self.primitives[right_name]
        self.primitives[name] = GeneralCSGPrimitive(
            left, right, CSGOperation.UNION, device=self.device
        )
        self._root_name = name
        return self
    
    def intersect(self, name: str, left_name: str, right_name: str) -> 'CSGSceneBuilder':
        """
        Create an intersection of two primitives (A * B).
        
        Args:
            name: Name for the resulting CSG primitive
            left_name: Name of left operand
            right_name: Name of right operand
            
        Returns:
            self for chaining
        """
        left = self.primitives[left_name]
        right = self.primitives[right_name]
        self.primitives[name] = GeneralCSGPrimitive(
            left, right, CSGOperation.INTERSECT, device=self.device
        )
        self._root_name = name
        return self
    
    def difference(self, name: str, left_name: str, right_name: str) -> 'CSGSceneBuilder':
        """
        Create a difference of two primitives (A - B).
        
        Args:
            name: Name for the resulting CSG primitive
            left_name: Name of left operand (the base)
            right_name: Name of right operand (subtracted)
            
        Returns:
            self for chaining
        """
        left = self.primitives[left_name]
        right = self.primitives[right_name]
        self.primitives[name] = GeneralCSGPrimitive(
            left, right, CSGOperation.DIFFERENCE, device=self.device
        )
        self._root_name = name
        return self
    
    def get(self, name: str) -> IPrimitiveAnchor:
        """
        Get a primitive by name.
        
        Args:
            name: Name of the primitive
            
        Returns:
            The primitive
        """
        return self.primitives[name]
    
    def build(self, root_name: Optional[str] = None) -> IPrimitiveAnchor:
        """
        Build the final scene.
        
        Args:
            root_name: Name of the root primitive. If None, uses the last added.
            
        Returns:
            The root primitive (or CompositePrimitive if multiple roots)
        """
        if root_name:
            return self.primitives[root_name]
        elif self._root_name:
            return self.primitives[self._root_name]
        else:
            # Return composite of all primitives
            return CompositePrimitive(list(self.primitives.values()))
    
    def build_composite(self, names: Optional[List[str]] = None) -> CompositePrimitive:
        """
        Build a composite containing specified primitives.
        
        Args:
            names: List of primitive names to include. If None, includes all.
            
        Returns:
            CompositePrimitive containing the specified primitives
        """
        if names:
            prims = [self.primitives[n] for n in names]
        else:
            prims = list(self.primitives.values())
        return CompositePrimitive(prims)
    
    def get_bounds(self, name: Optional[str] = None) -> AABB:
        """
        Get the bounding box of a primitive.
        
        Args:
            name: Name of primitive. If None, uses root.
            
        Returns:
            AABB bounding box
        """
        prim = self.primitives.get(name or self._root_name)
        if prim:
            return prim.get_spatial_bound()
        raise ValueError(f"Primitive '{name}' not found")
    
    def __repr__(self) -> str:
        names = list(self.primitives.keys())
        return f"CSGSceneBuilder(primitives={names}, root={self._root_name})"

