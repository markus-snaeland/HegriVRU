"""
Ingestion (Alchemy)
===================

Imports 3D Manufacturing Format (.3mf) files and converts them into
optical primitive hierarchies suitable for HegriVRU.

Process:
1. Load 3MF file via Trimesh.
2. Extract world-space meshes.
3. Group by material.
4. Decompose non-convex meshes into convex sub-volumes.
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
from src.alchemy.transmutation import decompose_to_convex, compute_adjacency_graph
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive
from src.primitives.material_compound import MaterialCompoundPrimitive
from src.primitives.composite import CompositePrimitive

logger = logging.getLogger(__name__)

class ThreeMFImporter:
    """
    Handles importing and processing of 3MF files.
    """
    
    def __init__(self, device: Union[str, torch.device] = 'cpu'):
        self.device = torch.device(device)

    def load(self, file_path: str, decompose: bool = True) -> IPrimitiveAnchor:
        """
        Load a 3MF file and return a root primitive (Composite).
        
        Args:
            file_path: Path to .3mf file.
            decompose: If True, performs convex decomposition on meshes.
            
        Returns:
            CompositePrimitive containing all objects in the scene.
        """
        try:
            # trimesh handles 3mf loading (usually requires 3mf-support or just unzipping XMLs)
            # 3MF is an archive. trimesh.load should handle it if 'lxml' is installed?
            # Actually trimesh native support for 3MF is limited. It often loads as a Scene.
            scene = trimesh.load(file_path, force='scene')
        except Exception as e:
            logger.error(f"Failed to load 3MF file: {e}")
            raise

        primitives: List[IPrimitiveAnchor] = []
        
        # Extract individual meshes with world transforms applied
        # scene.dump() returns a list of primitives (Trimesh objects) with transforms applied
        meshes = scene.dump(concatenate=False)
        
        if isinstance(meshes, trimesh.Trimesh):
            meshes = [meshes]
            
        logger.info(f"Loaded {len(meshes)} meshes from {file_path}")
        
        for i, mesh in enumerate(meshes):
            # 1. Process Material
            # trimesh stores visuals. We need to map this to our MaterialTensor ID.
            # For now, we assign a unique ID or use color as a hash.
            # We'll default to ID = i+1 for distinct objects.
            material_id = i + 1
            
            # Check for name or metadata to improve material mapping
            mesh_name = getattr(mesh, 'metadata', {}).get('name', f"Mesh_{i}")
            logger.info(f"Processing mesh: {mesh_name} (ID {material_id})")
            
            # 2. Decompose if needed
            if decompose:
                logger.info(f"Decomposing mesh {i} ({len(mesh.faces)} faces)...")
                convex_parts = decompose_to_convex(mesh)
            else:
                # Assume it's convex (dangerous)
                convex_parts = [mesh]
                
            # 3. Create Convex Primitives
            convex_prims = []
            for part in convex_parts:
                # Trimesh faces and vertices
                v = part.vertices
                f = part.faces
                n = part.face_normals
                
                prim = ConvexPolyhedronPrimitive(v, f, n, material_id=material_id)
                convex_prims.append(prim)
                
            # 4. Create Compound
            if len(convex_prims) == 1:
                # Single convex part - no compound needed?
                # Actually MaterialCompound handles the logic of "being a volume". 
                # A single convex primitive is a valid IPrimitiveAnchor, but doesn't track internal path length properly?
                # ConvexPolyhedronPrimitive assumes external hit.
                # So we can return it directly.
                primitives.append(convex_prims[0])
            else:
                # Multiple parts - need adjacency
                logger.info(f"Computing adjacency for {len(convex_parts)} parts...")
                adjacency = compute_adjacency_graph(convex_parts)
                
                compound = MaterialCompoundPrimitive(convex_prims, adjacency)
                primitives.append(compound)
                
        # Return a composite of all objects
        return CompositePrimitive(primitives)
