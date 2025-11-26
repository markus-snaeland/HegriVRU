"""
Composite Primitive - CSG Union via Ray Routing
===============================================

A physics-first composition of multiple optical primitives.
Light encounters the nearest surface first, following least-action principle.

Physics:
    Routing ℛ_union(x, ω) = ℛ_nearest(x, ω) where nearest ≡ min_i(t_i)
    Angular divergence: δΩ_union = max_i(δΩ_i) (conservative bound per Theorem 1.1)

References:
    TECHNICAL_SPEC.md §3.1: CSG Union with Optics-First Composition
"""

import torch
from typing import List, Tuple

from src.core.contracts import IPrimitiveAnchor
from src.manifold_engine.core.data_structures import (
    WavePacket3D,
    RoutingTensor3D,
    AABB
)

from src.training.sampling import SamplingConfig

class CompositePrimitive(IPrimitiveAnchor):
    """
    CSG Union of optical primitives via nearest-surface routing.
    """
    
    def __init__(self, primitives: List[IPrimitiveAnchor]):
        if not primitives:
            raise ValueError("Composite requires at least one primitive")
        
        self.primitives = primitives
        self.device = primitives[0].device

    def distill(self, config: SamplingConfig = None) -> 'NeuralHologramPrimitive':
        """
        Distill this composite into a Neural Hologram.
        
        Orchestrates the training process:
        1. Generate comprehensive training data (Adaptive Sampling).
        2. Train SIREN student model.
        3. Return runtime primitive.
        """
        from src.manifold_engine.distillery.trainer import HologramTrainer
        from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive
        
        config = config or SamplingConfig(device=self.device)
        
        # 1. Initialize Trainer
        trainer = HologramTrainer(device=self.device)
        trainer.teacher_object = self
        trainer.aabb = self.get_spatial_bound()
        
        # 2. Generate Data (The "Ticket Price")
        # This uses PhaseSpaceSampler internally
        print(f"Distilling composite... (Adaptive Sampling: {config.use_adaptive})")
        result = trainer.generate_adaptive_dataset(config)
        print(result)
        
        if trainer.train_inputs is None:
            raise RuntimeError("Failed to generate training data")
            
        # 3. Train Model
        # Input 7D -> Output 4D (Routing)
        trainer.initialize_model(hidden_dim=256, layers=5)
        
        print("Training SIREN...")
        epochs = 500 # Default for distillation
        for i in range(epochs):
            loss = trainer.train_epoch()
            if i % 100 == 0:
                print(f"  Epoch {i}: Loss = {loss:.6f}")
                
        # 4. Create Primitive
        metadata = {
            'source': 'CompositePrimitive',
            'epochs': epochs,
            'final_loss': trainer.loss_history[-1] if trainer.loss_history else 0.0
        }
        
        return NeuralHologramPrimitive(
            model=trainer.model,
            bounds=trainer.aabb,
            metadata=metadata,
            device=self.device
        )

    def get_spatial_bound(self) -> AABB:
        """Union of all primitive bounding boxes."""
        bounds = [p.get_spatial_bound() for p in self.primitives]
        mins = torch.stack([b.min_corner for b in bounds])
        maxs = torch.stack([b.max_corner for b in bounds])
        return AABB(mins.min(dim=0)[0], maxs.max(dim=0)[0])

    def query_manifold(
        self,
        local_rays: WavePacket3D,
        lod_budget: torch.Tensor
    ) -> RoutingTensor3D:
        """
        Route photons to nearest surface (least action principle).
        """
        # Query all primitives
        responses = [
            prim.query_manifold(local_rays, lod_budget)
            for prim in self.primitives
        ]
        
        # Find nearest valid intersection
        # responses[i] is RoutingTensor3D
        
        # Extract depths
        depths = []
        for r in responses:
            # Use geometric depth, but check hit_mask
            d = r.geometric_depth.squeeze(-1)
            # If not hit, depth is infinite
            # hit_mask might be [N, 1] or [N]
            mask = r.hit_mask.squeeze()
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            
            safe_d = torch.where(mask, d, torch.tensor(float('inf'), device=self.device))
            depths.append(safe_d)
            
        depths_stack = torch.stack(depths, dim=1) # [N, num_prims]
        
        min_depth, nearest_idx = depths_stack.min(dim=1) # [N]
        
        # Compose result
        N = local_rays.origins.shape[0]
        
        # We need to select from responses based on nearest_idx
        # This is inefficient in python loop but safe
        
        # Initialize with first primitive's result structure (clone to be safe)
        # Or create zeros
        # Better to gather.
        
        # We can't easily gather from a list of objects without stacking them.
        # Let's iterate per ray or use masks if num_prims is small.
        
        # Optimized: Iterate primitives and update where it is the winner
        
        final_next_dir = torch.zeros_like(local_rays.directions)
        final_normal = torch.zeros_like(local_rays.directions)
        final_depth = torch.zeros_like(min_depth).unsqueeze(-1)
        final_hit = torch.zeros_like(min_depth, dtype=torch.bool)
        final_delta = torch.zeros_like(min_depth).unsqueeze(-1)
        
        # We need a base routing tensor to fill
        # Let's start with the first one (even if not hit)
        # Actually, better to loop and mask.
        
        final_routing = None
        
        for i, resp in enumerate(responses):
            is_winner = (nearest_idx == i) & (min_depth < float('inf'))
            
            if final_routing is None:
                final_routing = resp
                # But we need to zero out non-winners? 
                # No, we will overwrite.
                # But resp has structure.
                # We want to create a new RoutingTensor that combines them.
                # Or copy resp 0 and update.
                
                # Let's construct fields
                final_next_dir = resp.next_direction.clone()
                final_normal = resp.surface_normal.clone()
                final_depth = resp.geometric_depth.clone()
                final_hit = resp.hit_mask.clone()
                final_delta = resp.delta_omega.clone()
                # ... copy other fields ...
            else:
                mask = is_winner.unsqueeze(-1)
                final_next_dir = torch.where(mask, resp.next_direction, final_next_dir)
                final_normal = torch.where(mask, resp.surface_normal, final_normal)
                final_depth = torch.where(mask, resp.geometric_depth, final_depth)
                final_hit = torch.where(is_winner.unsqueeze(-1) if resp.hit_mask.dim()>1 else is_winner, resp.hit_mask, final_hit)
                final_delta = torch.where(mask, resp.delta_omega, final_delta)
                
        return RoutingTensor3D(
            next_direction=final_next_dir,
            surface_normal=final_normal,
            geometric_depth=final_depth,
            hit_mask=final_hit,
            delta_omega=final_delta,
            material_id=torch.zeros_like(final_depth, dtype=torch.long), # TODO: Propagate material ID
            angular_divergence=torch.zeros_like(final_depth)
        )

    def get_frequency_bound(self) -> float:
        return max(p.get_frequency_bound() for p in self.primitives)

    def get_conservative_divergence_bound(self, region: AABB) -> float:
        return max(p.get_conservative_divergence_bound(region) for p in self.primitives)

    def get_material_lipschitz(self) -> float:
        return max(p.get_material_lipschitz() for p in self.primitives)

    def validate_bounded_divergence(self) -> bool:
        return all(p.validate_bounded_divergence() for p in self.primitives)

    def delta_P(self, x: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        # Conservative: max of children
        return torch.stack([p.delta_P(x, omega) for p in self.primitives]).max(dim=0)[0]
