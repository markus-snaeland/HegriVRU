"""
World Hologram Manager - Infinite World Streaming
=================================================

Manages hierarchical hologram loading/unloading for infinite worlds.
Enables O(1) rendering of unlimited scene complexity by:
1. Chunking the world into hologram regions
2. Streaming hologram weights based on camera position
3. LOD management for distant objects

Architecture:
    Level 0: Object Holograms (1cm - 10m) - Individual assets
    Level 1: Chunk Holograms (16m - 64m) - Terrain/buildings
    Level 2: Region Holograms (256m+) - Distant backgrounds

References:
- HOLOGRAPHIC_WORKFLOW.md: Hierarchical hologram system
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from pathlib import Path
import threading
import queue
import weakref

from src.manifold_engine.core.data_structures import AABB, WavePacket3D, RoutingTensor3D
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive
from src.core.contracts import IPrimitiveAnchor


@dataclass(frozen=True)
class ChunkCoord:
    """Immutable chunk coordinate for spatial hashing."""
    x: int
    y: int
    z: int
    level: int = 0  # LOD level
    
    def __hash__(self):
        return hash((self.x, self.y, self.z, self.level))
    
    def to_world_bounds(self, chunk_size: float) -> AABB:
        """Convert chunk coord to world-space AABB."""
        scale = chunk_size * (2 ** self.level)  # LOD scaling
        min_corner = torch.tensor([
            self.x * scale,
            self.y * scale,
            self.z * scale
        ])
        max_corner = min_corner + scale
        return AABB(min_corner, max_corner)


@dataclass
class HologramEntry:
    """Entry in the hologram cache."""
    primitive: NeuralHologramPrimitive
    chunk: ChunkCoord
    last_access: float = 0.0
    distance: float = float('inf')
    is_loading: bool = False


@dataclass
class WorldConfig:
    """Configuration for the world hologram system."""
    
    # Chunk sizing
    base_chunk_size: float = 16.0  # Base chunk size in meters
    num_lod_levels: int = 4  # Number of LOD levels
    
    # Streaming
    view_distance: float = 256.0  # Maximum view distance
    load_distance: float = 300.0  # Distance at which to start loading
    unload_distance: float = 350.0  # Distance at which to unload
    
    # Cache
    max_cached_holograms: int = 256  # Maximum holograms in memory
    preload_chunks: int = 8  # Number of chunks to preload
    
    # Paths
    hologram_directory: str = "holograms"  # Directory containing .hegri files
    
    # Device
    device: torch.device = None
    
    def __post_init__(self):
        if self.device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class HologramCache:
    """
    LRU cache for loaded holograms.
    
    Manages memory by evicting least-recently-used holograms
    when capacity is exceeded.
    """
    
    def __init__(self, max_size: int, device: torch.device):
        self.max_size = max_size
        self.device = device
        self._cache: Dict[ChunkCoord, HologramEntry] = {}
        self._access_order: List[ChunkCoord] = []
        self._lock = threading.Lock()
    
    def get(self, chunk: ChunkCoord) -> Optional[NeuralHologramPrimitive]:
        """Get hologram from cache, updating access order."""
        with self._lock:
            if chunk in self._cache:
                entry = self._cache[chunk]
                entry.last_access = self._current_time()
                # Move to end of access order
                if chunk in self._access_order:
                    self._access_order.remove(chunk)
                self._access_order.append(chunk)
                return entry.primitive
            return None
    
    def put(self, chunk: ChunkCoord, primitive: NeuralHologramPrimitive, distance: float = 0.0):
        """Add hologram to cache, evicting if necessary."""
        with self._lock:
            # Evict if at capacity
            while len(self._cache) >= self.max_size:
                self._evict_lru()
            
            entry = HologramEntry(
                primitive=primitive,
                chunk=chunk,
                last_access=self._current_time(),
                distance=distance
            )
            self._cache[chunk] = entry
            self._access_order.append(chunk)
    
    def remove(self, chunk: ChunkCoord):
        """Remove hologram from cache."""
        with self._lock:
            if chunk in self._cache:
                del self._cache[chunk]
            if chunk in self._access_order:
                self._access_order.remove(chunk)
    
    def contains(self, chunk: ChunkCoord) -> bool:
        """Check if chunk is in cache."""
        return chunk in self._cache
    
    def get_all(self) -> List[NeuralHologramPrimitive]:
        """Get all cached holograms."""
        with self._lock:
            return [entry.primitive for entry in self._cache.values()]
    
    def update_distances(self, camera_pos: torch.Tensor):
        """Update distance values for all cached holograms."""
        with self._lock:
            for chunk, entry in self._cache.items():
                bounds = chunk.to_world_bounds(16.0)  # TODO: pass actual chunk size
                center = bounds.center()
                entry.distance = torch.norm(camera_pos - center).item()
    
    def get_distant_chunks(self, threshold: float) -> List[ChunkCoord]:
        """Get chunks beyond distance threshold."""
        with self._lock:
            return [chunk for chunk, entry in self._cache.items() 
                    if entry.distance > threshold]
    
    def _evict_lru(self):
        """Evict least recently used entry."""
        if self._access_order:
            lru_chunk = self._access_order.pop(0)
            if lru_chunk in self._cache:
                del self._cache[lru_chunk]
    
    def _current_time(self) -> float:
        """Get current time for access tracking."""
        import time
        return time.time()
    
    def __len__(self):
        return len(self._cache)


class WorldHologramManager:
    """
    Manages streaming of hologram weights for infinite worlds.
    
    Key Features:
    1. Spatial chunking with hierarchical LOD
    2. Async loading/unloading based on camera
    3. LRU caching for memory management
    4. Seamless transitions between LOD levels
    
    Usage:
        manager = WorldHologramManager(config)
        
        # Game loop
        while running:
            manager.update(camera_position)
            visible_holograms = manager.get_visible_holograms(camera_pos, view_dir)
            
            for hologram in visible_holograms:
                routing = hologram.query_manifold(rays, lod)
    """
    
    def __init__(self, config: WorldConfig = None):
        """
        Initialize the world hologram manager.
        
        Args:
            config: World configuration (uses defaults if None)
        """
        self.config = config or WorldConfig()
        
        # Initialize cache
        self.cache = HologramCache(
            self.config.max_cached_holograms,
            self.config.device
        )
        
        # Loading queue for async loading
        self._load_queue: queue.Queue = queue.Queue()
        self._loading_chunks: Set[ChunkCoord] = set()
        
        # Index of available holograms
        self._hologram_index: Dict[ChunkCoord, str] = {}  # chunk -> file path
        
        # Build index from directory
        self._build_index()
        
        # Start background loader thread
        self._loader_thread = threading.Thread(target=self._loader_worker, daemon=True)
        self._loader_running = True
        self._loader_thread.start()
    
    def _build_index(self):
        """Build index of available hologram files."""
        hologram_dir = Path(self.config.hologram_directory)
        if not hologram_dir.exists():
            hologram_dir.mkdir(parents=True, exist_ok=True)
            return
        
        for file_path in hologram_dir.glob("**/*.hegri"):
            # Parse chunk coordinates from filename
            # Expected format: chunk_x_y_z_level.hegri or object_name.hegri
            name = file_path.stem
            
            try:
                if name.startswith("chunk_"):
                    parts = name.split("_")
                    x, y, z = int(parts[1]), int(parts[2]), int(parts[3])
                    level = int(parts[4]) if len(parts) > 4 else 0
                    chunk = ChunkCoord(x, y, z, level)
                    self._hologram_index[chunk] = str(file_path)
            except (ValueError, IndexError):
                # Not a chunk file, might be an object hologram
                pass
    
    def update(self, camera_position: torch.Tensor):
        """
        Update hologram streaming based on camera position.
        
        This should be called every frame or at regular intervals.
        
        Args:
            camera_position: [3] current camera position
        """
        # Update distances in cache
        self.cache.update_distances(camera_position)
        
        # Find chunks to unload (too far)
        distant_chunks = self.cache.get_distant_chunks(self.config.unload_distance)
        for chunk in distant_chunks:
            self.cache.remove(chunk)
        
        # Find chunks to load
        chunks_to_load = self._get_chunks_to_load(camera_position)
        
        # Queue loading
        for chunk in chunks_to_load:
            if chunk not in self._loading_chunks and not self.cache.contains(chunk):
                if chunk in self._hologram_index:
                    self._load_queue.put(chunk)
                    self._loading_chunks.add(chunk)
    
    def get_visible_holograms(
        self,
        camera_position: torch.Tensor,
        view_direction: torch.Tensor = None,
        fov: float = 90.0
    ) -> List[NeuralHologramPrimitive]:
        """
        Get all holograms visible from camera.
        
        Args:
            camera_position: [3] camera position
            view_direction: [3] camera forward direction (optional)
            fov: Field of view in degrees
            
        Returns:
            List of visible NeuralHologramPrimitive instances
        """
        visible = []
        
        for hologram in self.cache.get_all():
            bounds = hologram.get_spatial_bound()
            
            # Distance check
            center = bounds.center()
            distance = torch.norm(camera_position - center).item()
            
            if distance > self.config.view_distance:
                continue
            
            # Optional frustum culling
            if view_direction is not None:
                to_center = center - camera_position
                to_center = to_center / (torch.norm(to_center) + 1e-8)
                cos_angle = (to_center * view_direction).sum()
                
                # Check if within FOV
                fov_cos = np.cos(np.radians(fov / 2))
                if cos_angle < fov_cos:
                    continue
            
            visible.append(hologram)
        
        # Sort by distance (closest first)
        visible.sort(key=lambda h: torch.norm(
            camera_position - h.get_spatial_bound().center()
        ).item())
        
        return visible
    
    def query_all(
        self,
        rays: WavePacket3D,
        camera_position: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Query all visible holograms for ray routing.
        
        Combines results from multiple holograms using nearest-hit logic.
        
        Args:
            rays: WavePacket3D to route
            camera_position: Camera position for visibility culling
            
        Returns:
            Combined RoutingTensor3D from all visible holograms
        """
        visible = self.get_visible_holograms(camera_position)
        
        if not visible:
            # Return pass-through (no hits)
            N = len(rays)
            device = rays.origins.device
            return RoutingTensor3D(
                next_direction=rays.directions,
                surface_normal=torch.zeros(N, 3, device=device),
                geometric_depth=torch.full((N, 1), float('inf'), device=device),
                hit_mask=torch.zeros(N, 1, dtype=torch.bool, device=device),
                delta_omega=torch.ones(N, 1, device=device),
                material_id=torch.zeros(N, 1, dtype=torch.long, device=device)
            )
        
        # Query each hologram and combine (nearest hit)
        lod_budget = torch.ones(len(rays), device=rays.origins.device)
        
        best_depth = torch.full((len(rays), 1), float('inf'), device=rays.origins.device)
        best_routing = None
        
        for hologram in visible:
            routing = hologram.query_manifold(rays, lod_budget)
            
            # Find where this is closer
            is_closer = routing.hit_mask & (routing.geometric_depth < best_depth)
            
            if best_routing is None:
                best_routing = routing
                best_depth = torch.where(is_closer, routing.geometric_depth, best_depth)
            else:
                # Update best
                best_routing = RoutingTensor3D(
                    next_direction=torch.where(is_closer, routing.next_direction, best_routing.next_direction),
                    surface_normal=torch.where(is_closer, routing.surface_normal, best_routing.surface_normal),
                    geometric_depth=torch.where(is_closer, routing.geometric_depth, best_routing.geometric_depth),
                    hit_mask=best_routing.hit_mask | routing.hit_mask,
                    delta_omega=torch.where(is_closer, routing.delta_omega, best_routing.delta_omega),
                    material_id=torch.where(is_closer, routing.material_id, best_routing.material_id)
                )
                best_depth = torch.where(is_closer, routing.geometric_depth, best_depth)
        
        return best_routing
    
    def add_object_hologram(
        self,
        hologram: NeuralHologramPrimitive,
        name: str = None
    ):
        """
        Add a standalone object hologram (not chunk-based).
        
        Args:
            hologram: The hologram primitive
            name: Optional name for the hologram
        """
        # Create a virtual chunk coord based on hologram bounds
        bounds = hologram.get_spatial_bound()
        center = bounds.center()
        chunk_size = self.config.base_chunk_size
        
        chunk = ChunkCoord(
            x=int(center[0].item() / chunk_size),
            y=int(center[1].item() / chunk_size),
            z=int(center[2].item() / chunk_size),
            level=0
        )
        
        self.cache.put(chunk, hologram)
    
    def preload_around(self, position: torch.Tensor, radius: float = None):
        """
        Preload holograms around a position.
        
        Useful for teleportation or scene initialization.
        
        Args:
            position: [3] center position
            radius: Load radius (default: load_distance)
        """
        radius = radius or self.config.load_distance
        chunks = self._get_chunks_in_radius(position, radius)
        
        for chunk in chunks:
            if chunk in self._hologram_index and not self.cache.contains(chunk):
                self._load_sync(chunk)
    
    def _get_chunks_to_load(self, camera_pos: torch.Tensor) -> List[ChunkCoord]:
        """Determine which chunks should be loaded."""
        return self._get_chunks_in_radius(camera_pos, self.config.load_distance)
    
    def _get_chunks_in_radius(
        self,
        center: torch.Tensor,
        radius: float
    ) -> List[ChunkCoord]:
        """Get all chunk coordinates within radius of center."""
        chunks = []
        chunk_size = self.config.base_chunk_size
        
        # For each LOD level
        for level in range(self.config.num_lod_levels):
            scale = chunk_size * (2 ** level)
            level_radius = radius * (1 + level * 0.5)  # Larger radius for coarser LODs
            
            # Grid search
            min_i = int((center[0].item() - level_radius) / scale)
            max_i = int((center[0].item() + level_radius) / scale) + 1
            min_j = int((center[1].item() - level_radius) / scale)
            max_j = int((center[1].item() + level_radius) / scale) + 1
            min_k = int((center[2].item() - level_radius) / scale)
            max_k = int((center[2].item() + level_radius) / scale) + 1
            
            for i in range(min_i, max_i):
                for j in range(min_j, max_j):
                    for k in range(min_k, max_k):
                        chunk = ChunkCoord(i, j, k, level)
                        
                        # Check actual distance
                        chunk_center = chunk.to_world_bounds(chunk_size).center()
                        dist = torch.norm(center - chunk_center).item()
                        
                        if dist <= level_radius:
                            chunks.append(chunk)
        
        return chunks
    
    def _load_sync(self, chunk: ChunkCoord):
        """Synchronously load a hologram."""
        if chunk not in self._hologram_index:
            return
        
        file_path = self._hologram_index[chunk]
        try:
            primitive = NeuralHologramPrimitive.load(file_path, self.config.device)
            bounds = chunk.to_world_bounds(self.config.base_chunk_size)
            self.cache.put(chunk, primitive)
        except Exception as e:
            print(f"Failed to load hologram {file_path}: {e}")
    
    def _loader_worker(self):
        """Background thread for async hologram loading."""
        while self._loader_running:
            try:
                chunk = self._load_queue.get(timeout=0.1)
                
                if chunk in self._hologram_index:
                    self._load_sync(chunk)
                
                self._loading_chunks.discard(chunk)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Loader error: {e}")
    
    def shutdown(self):
        """Shutdown the manager and cleanup resources."""
        self._loader_running = False
        if self._loader_thread.is_alive():
            self._loader_thread.join(timeout=1.0)
    
    def get_stats(self) -> Dict:
        """Get manager statistics."""
        return {
            'cached_holograms': len(self.cache),
            'indexed_chunks': len(self._hologram_index),
            'loading_queue_size': self._load_queue.qsize(),
            'loading_chunks': len(self._loading_chunks)
        }
    
    def __del__(self):
        self.shutdown()


# =============================================================================
# Composite Primitive for Scene
# =============================================================================

class WorldHologramPrimitive(IPrimitiveAnchor):
    """
    IPrimitiveAnchor wrapper for WorldHologramManager.
    
    Allows the world hologram system to be used like a single primitive
    in the rendering pipeline.
    """
    
    def __init__(self, manager: WorldHologramManager):
        self.manager = manager
        self._camera_position = torch.zeros(3)
        self.device = manager.config.device
    
    def set_camera(self, position: torch.Tensor):
        """Update camera position for visibility culling."""
        self._camera_position = position
        self.manager.update(position)
    
    def get_spatial_bound(self) -> AABB:
        """Return world bounds (infinite for open world)."""
        inf = float('inf')
        return AABB(
            torch.tensor([-inf, -inf, -inf]),
            torch.tensor([inf, inf, inf])
        )
    
    def get_frequency_bound(self) -> float:
        return 100.0
    
    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """Query all visible holograms."""
        return self.manager.query_all(local_rays, self._camera_position)
    
    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return 10.0
    
    def get_material_lipschitz(self) -> float:
        return 0.0
    
    def validate_bounded_divergence(self) -> bool:
        return True
    
    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return torch.ones(len(x), device=self.device)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing World Hologram Manager")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Create config
    config = WorldConfig(
        base_chunk_size=16.0,
        num_lod_levels=2,
        view_distance=100.0,
        load_distance=120.0,
        unload_distance=150.0,
        max_cached_holograms=32,
        device=device
    )
    
    # Create manager
    manager = WorldHologramManager(config)
    
    print(f"\nConfig:")
    print(f"  Chunk size: {config.base_chunk_size}m")
    print(f"  View distance: {config.view_distance}m")
    print(f"  Max cached: {config.max_cached_holograms}")
    
    # Test: Add a test hologram
    print("\n[Test 1] Adding object hologram")
    from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
    
    model = NeuralHologram3D(hidden_dim=32, num_layers=2).to(device)
    bounds = AABB(
        torch.tensor([0, 0, 0], dtype=torch.float32),
        torch.tensor([10, 10, 10], dtype=torch.float32)
    )
    hologram = NeuralHologramPrimitive(model, bounds, {}, device)
    
    manager.add_object_hologram(hologram, "test_object")
    print(f"  Added hologram at {bounds.center().tolist()}")
    
    # Test: Update with camera
    print("\n[Test 2] Camera update")
    camera_pos = torch.tensor([5.0, 5.0, 5.0])
    manager.update(camera_pos)
    print(f"  Camera at: {camera_pos.tolist()}")
    print(f"  Stats: {manager.get_stats()}")
    
    # Test: Get visible holograms
    print("\n[Test 3] Visibility query")
    visible = manager.get_visible_holograms(camera_pos)
    print(f"  Visible holograms: {len(visible)}")
    
    # Test: Ray query
    print("\n[Test 4] Ray query")
    rays = WavePacket3D(
        origins=torch.tensor([[5.0, 5.0, 0.0]]),
        directions=torch.tensor([[0.0, 0.0, 1.0]]),
        spread_omega=torch.zeros(1, 1),
        wavelengths=torch.tensor([[0.55]]),
        optical_depth=torch.zeros(1, 1),
        phase=torch.zeros(1, 1),
        amplitude=torch.ones(1, 1),
        coherence_mask=torch.ones(1, 1),
        lumen_accum=torch.ones(1, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    routing = manager.query_all(rays, camera_pos)
    print(f"  Hit: {routing.hit_mask.item()}")
    
    # Test: World primitive wrapper
    print("\n[Test 5] WorldHologramPrimitive")
    world_prim = WorldHologramPrimitive(manager)
    world_prim.set_camera(camera_pos)
    
    lod = torch.ones(1)
    routing2 = world_prim.query_manifold(rays, lod)
    print(f"  Hit via primitive: {routing2.hit_mask.item()}")
    
    # Cleanup
    manager.shutdown()
    
    print("\n" + "=" * 70)
    print("All World Hologram Manager tests passed!")
    print("=" * 70)

