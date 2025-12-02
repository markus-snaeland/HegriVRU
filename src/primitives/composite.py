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
            d = r.geometric_depth.squeeze(-1) if r.geometric_depth.dim() > 1 else r.geometric_depth
            # If not hit, depth is infinite
            # hit_mask might be [N, 1] or [N] or even [1, 1] for single ray
            mask = r.hit_mask.squeeze()
            if mask.dim() == 0: mask = mask.unsqueeze(0)
            # Ensure d is also 1D
            if d.dim() == 0: d = d.unsqueeze(0)
            
            safe_d = torch.where(mask, d, torch.tensor(float('inf'), device=self.device))
            depths.append(safe_d)
            
        depths_stack = torch.stack(depths, dim=1) # [N, num_prims]
        
        min_depth, nearest_idx = depths_stack.min(dim=1) # [N]
        
        # Compose result
        N = local_rays.origins.shape[0]
        
        # Initialize accumulators with the first primitive's structure (cloned)
        # We will overwrite based on winner mask
        
        # Helper to gather fields
        def gather_field(field_name, default_val=None):
            # Stack fields from all responses
            # Handle None fields and ensure consistent shapes
            tensors = []
            for r in responses:
                val = getattr(r, field_name)
                if val is None:
                    # Create dummy tensor matching shape of others
                    if default_val is not None:
                        val = default_val
                    else:
                        # Try to infer from next_direction
                        shape = list(r.next_direction.shape)
                        # If vector field (pol, pos, normal) -> [N, 3]
                        # If scalar (opl, phase, amp) -> [N, 1]
                        if field_name in ['next_polarization', 'next_position', 'surface_normal']:
                            shape[-1] = 3
                        else:
                            shape[-1] = 1
                        val = torch.zeros(shape, device=self.device)
                
                # Ensure consistent dimensions for stacking
                # All tensors should be [N, ...] where N matches
                if val.dim() == 1:
                    val = val.unsqueeze(-1)  # [N] -> [N, 1]
                elif val.dim() == 0:
                    val = val.unsqueeze(0).unsqueeze(-1)  # [] -> [1, 1]
                
                tensors.append(val)
            
            stacked = torch.stack(tensors, dim=1) # [N, num_prims, ...]
            
            # Gather
            # nearest_idx: [N] -> [N, 1, ...]
            idx_expanded = nearest_idx.view(N, 1, *([1]*(stacked.dim()-2)))
            idx_expanded = idx_expanded.expand(-1, -1, *stacked.shape[2:])
            
            gathered = torch.gather(stacked, 1, idx_expanded).squeeze(1)
            return gathered

        final_next_dir = gather_field('next_direction')
        final_normal = gather_field('surface_normal')
        final_depth = gather_field('geometric_depth')
        final_hit = gather_field('hit_mask')
        final_delta = gather_field('delta_omega')
        final_mat_id = gather_field('material_id')
        final_phase = gather_field('phase_shift')
        final_opl = gather_field('optical_path_length')
        final_amp = gather_field('fresnel_coeff')
        final_pol = gather_field('next_polarization')
        final_pos = gather_field('next_position')
        
        # Handle misses (infinite depth)
        # If min_depth is inf, then no hit.
        # We should probably return the "miss" state (pass through)
        # But query_manifold usually returns "what happened".
        # If no hit, hit_mask is False.
        
        # Ensure hit_mask is consistent with min_depth
        no_hit = min_depth == float('inf')
        final_hit = final_hit & (~no_hit.unsqueeze(-1))
        
        return RoutingTensor3D(
            next_direction=final_next_dir,
            surface_normal=final_normal,
            geometric_depth=final_depth,
            hit_mask=final_hit,
            delta_omega=final_delta,
            material_id=final_mat_id,
            phase_shift=final_phase,
            optical_path_length=final_opl,
            fresnel_coeff=final_amp,
            next_polarization=final_pol,
            next_position=final_pos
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
