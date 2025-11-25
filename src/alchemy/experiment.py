"""
The Bench Experiment (Alchemy)
==============================

Defines the recipe for a simulation:
- Geometry sources
- Material assignments
- Light source configuration
- Detector placement
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import torch
import logging

from src.core.contracts import IPrimitiveAnchor
from src.primitives.composite import CompositePrimitive
from src.alchemy.ingestion import ThreeMFImporter
from src.alchemy.materials import get_material, MaterialProfile

logger = logging.getLogger(__name__)

@dataclass
class LightSourceConfig:
    """Definition of a light source."""
    type: str = "planar" # planar, point, laser
    origin: Tuple[float, float, float] = (0, 0, 0)
    direction: Tuple[float, float, float] = (0, 0, 1)
    wavelengths: List[float] = field(default_factory=lambda: [0.55]) # microns
    divergence: float = 0.0 # radians
    power: float = 1.0 # Watts
    size: float = 1.0 # Radius/Width

@dataclass
class DetectorConfig:
    """Definition of a detector."""
    origin: Tuple[float, float, float] = (0, 0, 5)
    normal: Tuple[float, float, float] = (0, 0, -1)
    up: Tuple[float, float, float] = (0, 1, 0)
    resolution: Tuple[int, int] = (512, 512)
    physical_size: Tuple[float, float] = (1.0, 1.0) # meters

@dataclass
class BenchExperiment:
    """
    A complete simulation recipe.
    """
    name: str
    geometry_files: List[str]
    material_map: Dict[str, str] = field(default_factory=dict) # File/Mesh Name -> Material Name
    light_source: LightSourceConfig = field(default_factory=LightSourceConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    
    def transmute(self, device: torch.device = torch.device("cpu")) -> IPrimitiveAnchor:
        """
        Run the Alchemical process: Ingest -> Transmute -> Manifold.
        """
        logger.info(f"Transmuting Experiment: {self.name}")
        importer = ThreeMFImporter(device=device)
        
        primitives = []
        
        for file_path in self.geometry_files:
            logger.info(f"Ingesting {file_path}...")
            # Note: Importer currently returns a Composite of one file.
            # We assume it handles decomposition internally.
            prim = importer.load(file_path, decompose=True)
            
            # Apply material map
            # This requires drilling into the primitive hierarchy to set material IDs.
            # This is complex if we don't have a traversable graph.
            # Primitive contracts don't expose 'set_material'.
            # But we know Concrete Types here.
            
            # TODO: Implement a visitor pattern or recursive update
            # For now, we rely on the Importer to have set a default, and we try to override if needed.
            # Actually, importer.load splits meshes. We need to match names.
            # Importer doesn't return names.
            
            # Enhancement: Pass material_map to importer?
            
            primitives.append(prim)
            
        if len(primitives) == 1:
            return primitives[0]
        else:
            return CompositePrimitive(primitives)
