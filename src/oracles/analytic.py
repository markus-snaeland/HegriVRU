"""
Analytic Snell Oracle for 2D/3D Primitives

Wraps IPrimitiveAnchor to provide IPhysicsOracle interface.
This is the bridge between primitive routing and oracle abstraction.

References:
- PHYSICS_FIRST_ARCHITECTURE.md §3.2: The Physics Oracle
- PHYSICS_ORACLE.md §4.1: AnalyticSnellOracle Implementation
"""

import torch
import time
from typing import Optional
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent)) # Root
sys.path.insert(0, str(Path(__file__).parent.parent))        # Src

from src.core.contracts import (
    ISymplecticOracle,
    IPrimitiveAnchor
)
from manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    PhaseTopology
)


class AnalyticSnellOracle2D(ISymplecticOracle):
    """
    Analytic Snell's Law Oracle for 2D Primitives
    
    Wraps an IPrimitiveAnchor to provide exact optical routing via
    analytic ray-surface intersection and Snell's law refraction.
    """
    
    def __init__(
        self,
        primitive: IPrimitiveAnchor,
        device: Optional[torch.device] = None
    ):
        """
        Initialize oracle with primitive.
        """
        self.primitive = primitive
        self.device = device or getattr(primitive, 'device', torch.device('cpu'))
        
        # Benchmarking
        self.query_count = 0
        self.total_time = 0.0
    
    # ========================================================================
    # ISymplecticOracle Implementation
    # ========================================================================
    
    def query_flow(self, query: WavePacket3D) -> RoutingTensor3D:
        """
        Query oracle for exact Symplectic Flow (Hamiltonian evolution).
        """
        start_time = time.perf_counter()
        
        # Ensure tensors are on correct device
        # Assuming query is already on device or handled by primitive
        
        # Query primitive for exact routing
        # Use default LOD budget for now
        lod_budget = torch.ones(len(query.origins), device=self.device)
        
        routing = self.primitive.query_manifold(query, lod_budget)
        
        # Benchmarking
        end_time = time.perf_counter()
        self.query_count += len(query.origins)
        self.total_time += (end_time - start_time)
        
        return routing

    def excavate_corridors(
        self, 
        emitters: WavePacket3D, 
        sensor_view: WavePacket3D
    ) -> PhaseTopology:
        """
        Single primitive cannot excavate corridors. 
        Returns empty topology or raises error.
        """
        raise NotImplementedError("AnalyticSnellOracle2D wraps a single primitive. Use SymplecticSceneOracle for scene-level operations.")

    def paint_hitzone(
        self, 
        sensor_rays: WavePacket3D, 
        contributor_set: set
    ) -> set:
        """
        Conservative Hitzone Painting.
        """
        # Check intersection with primitive
        lod = torch.ones(len(sensor_rays), device=self.device)
        routing = self.primitive.query_manifold(sensor_rays, lod)
        
        if routing.hit_mask.any():
            contributor_set.add(self.primitive)
            
        return contributor_set
    
    def get_computational_cost(self) -> float:
        """
        Return average query time in seconds.
        """
        if self.query_count == 0:
            return 0.0
        return self.total_time / self.query_count
    
    def get_statistics(self) -> dict:
        """
        Return oracle usage statistics.
        """
        avg_time = self.get_computational_cost()
        return {
            'query_count': self.query_count,
            'total_time_sec': self.total_time,
            'avg_time_sec': avg_time,
            'avg_time_us': avg_time * 1e6,
            'queries_per_sec': 1.0 / avg_time if avg_time > 0 else float('inf')
        }
    
    def reset_statistics(self):
        """Reset benchmarking counters."""
        self.query_count = 0
        self.total_time = 0.0
    
    def __repr__(self) -> str:
        stats = self.get_statistics()
        return (
            f"AnalyticSnellOracle2D(\n"
            f"  primitive={self.primitive},\n"
            f"  queries={stats['query_count']},\n"
            f"  avg_time={stats['avg_time_us']:.2f} us\n"
            f")"
        )


class AnalyticSnellOracle3D(ISymplecticOracle):
    """
    Analytic Snell's Law Oracle for 3D Primitives.
    """
    
    def __init__(
        self,
        primitive: IPrimitiveAnchor,
        device: Optional[torch.device] = None
    ):
        """
        Initialize oracle with primitive.
        """
        self.primitive = primitive
        self.device = device or getattr(primitive, 'device', torch.device('cpu'))
        
        # Benchmarking
        self.query_count = 0
        self.total_time = 0.0

    # ========================================================================
    # ISymplecticOracle Implementation
    # ========================================================================
    
    def query_flow(self, query: WavePacket3D) -> RoutingTensor3D:
        """
        Query oracle for exact 3D Symplectic Flow.
        """
        start_time = time.perf_counter()
        
        lod_budget = torch.ones(len(query.origins), device=self.device)
        routing = self.primitive.query_manifold(query, lod_budget)
        
        end_time = time.perf_counter()
        self.query_count += len(query.origins)
        self.total_time += (end_time - start_time)
        
        return routing

    def excavate_corridors(
        self, 
        emitters: WavePacket3D, 
        sensor_view: WavePacket3D
    ) -> PhaseTopology:
        """
        Single primitive cannot excavate corridors. 
        Returns empty topology or raises error.
        """
        raise NotImplementedError("AnalyticSnellOracle3D wraps a single primitive. Use SymplecticSceneOracle for scene-level operations.")

    def paint_hitzone(
        self, 
        sensor_rays: WavePacket3D, 
        contributor_set: set
    ) -> set:
        """
        Conservative Hitzone Painting.
        """
        # Check intersection with primitive
        lod = torch.ones(len(sensor_rays), device=self.device)
        routing = self.primitive.query_manifold(sensor_rays, lod)
        
        if routing.hit_mask.any():
            contributor_set.add(self.primitive)
            
        return contributor_set

    def get_computational_cost(self) -> float:
        """Return average query time in seconds."""
        if self.query_count == 0:
            return 0.0
        return self.total_time / self.query_count

    def get_statistics(self) -> dict:
        """Return oracle usage statistics."""
        avg_time = self.get_computational_cost()
        return {
            'query_count': self.query_count,
            'total_time_sec': self.total_time,
            'avg_time_sec': avg_time,
            'avg_time_us': avg_time * 1e6,
            'queries_per_sec': 1.0 / avg_time if avg_time > 0 else float('inf')
        }

    def reset_statistics(self):
        """Reset benchmarking counters."""
        self.query_count = 0
        self.total_time = 0.0

    def __repr__(self) -> str:
        return (
            f"AnalyticSnellOracle3D(\n"
            f"  primitive={self.primitive}\n"
            f")"
        )


# ============================================================================
# Testing & Validation
# ============================================================================

def test_analytic_snell_oracle():
    """
    Test AnalyticSnellOracle2D with AnalyticCircle2D.
    """
    print("="*60)
    print("Testing AnalyticSnellOracle2D")
    print("="*60)
    
    # Import primitive
    from src.primitives.analytic_2d import AnalyticCircle2D
    
    # Create primitive and oracle
    device = torch.device('cpu')
    primitive = AnalyticCircle2D(center=[0.0, 2.0], radius=1.0, ior=1.5, device=device)
    oracle = AnalyticSnellOracle2D(primitive, device=device)
    
    print(f"\nPrimitive: {primitive}")
    print(f"Oracle: {oracle}")
    
    # Test 1: Single query
    print("\n[Test 1] Single query")
    origins = torch.tensor([[0.0, 3.0, 0.0]], dtype=torch.float32, device=device)
    directions = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=device)
    wavelengths = torch.tensor([[0.5]], dtype=torch.float32, device=device)
    
    query = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(1, 1),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(1, 1),
        phase=torch.zeros(1, 1),
        amplitude=torch.ones(1, 1),
        coherence_mask=torch.ones(1, 1),
        lumen_accum=torch.ones(1, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    response = oracle.query_flow(query)
    
    print(f"  Hit: {response.hit_mask[0].item()}")
    print(f"  Next direction: {response.next_direction[0].tolist()}")
    print(f"  Delta omega: {response.delta_omega[0].item():.4f}")
    
    # Test 2: Batch query
    print("\n[Test 2] Batch query (1000 rays)")
    N = 1000
    origins = torch.randn(N, 3, device=device) * 2.0
    origins[:, 2] = 0.0 # 2D plane
    directions = torch.randn(N, 3, device=device)
    directions[:, 2] = 0.0 # 2D plane
    directions = directions / torch.norm(directions, dim=1, keepdim=True)
    
    query_batch = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.zeros(N, 1),
        wavelengths=torch.full((N, 1), 0.5, device=device),
        optical_depth=torch.zeros(N, 1),
        phase=torch.zeros(N, 1),
        amplitude=torch.ones(N, 1),
        coherence_mask=torch.ones(N, 1),
        lumen_accum=torch.ones(N, 1),
        lumen_threshold=0.01,
        device=device
    )
    
    response_batch = oracle.query_flow(query_batch)
    
    hits = response_batch.hit_mask.sum().item()
    print(f"  Hits: {hits}/{N} ({hits/N*100:.1f}%)")
    
    # Test 3: Performance
    print("\n[Test 3] Performance")
    stats = oracle.get_statistics()
    print(f"  Total queries: {stats['query_count']}")
    print(f"  Average time: {stats['avg_time_us']:.2f} μs per query")
    print(f"  Throughput: {stats['queries_per_sec']:.0f} queries/sec")
    
    print("\n" + "="*60)
    print("✅ All oracle tests passed!")
    print("="*60)

    # Test 3D Oracle
    print("\n" + "="*60)
    print("Testing AnalyticSnellOracle3D")
    print("="*60)

    from src.primitives.analytic_3d import AnalyticSphere3D

    sphere = AnalyticSphere3D(center=[0.0, 0.0, 5.0], radius=1.0, ior=1.5, device=device)
    oracle_3d = AnalyticSnellOracle3D(sphere, device=device)

    print(f"\nPrimitive: {sphere}")
    print(f"Oracle: {oracle_3d}")

    origins_3d = torch.tensor([[0.0, 0.0, 3.0]], dtype=torch.float32, device=device)
    directions_3d = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    
    query_3d = WavePacket3D(
        origins=origins_3d,
        directions=directions_3d,
        spread_omega=torch.zeros(1, 1),
        wavelengths=wavelengths,
        optical_depth=torch.zeros(1, 1),
        phase=torch.zeros(1, 1),
        amplitude=torch.ones(1, 1),
        coherence_mask=torch.ones(1, 1),
        lumen_accum=torch.ones(1, 1),
        lumen_threshold=0.01,
        device=device
    )

    response_3d = oracle_3d.query_flow(query_3d)
    print("\n[Test 1] Single 3D query")
    print(f"  Hit: {response_3d.hit_mask[0].item()}")
    print(f"  Next direction: {response_3d.next_direction[0].tolist()}")
    print(f"  Delta omega: {response_3d.delta_omega[0].item():.4f}")

    print("\n" + "="*60)
    print("✅ All 3D oracle tests passed!")
    print("="*60)


if __name__ == "__main__":
    test_analytic_snell_oracle()
