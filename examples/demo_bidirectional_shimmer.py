import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D
from src.manifold_engine.distillery.forward_renderer import HolographicInstance, LightQuanta, ForwardRenderer

class BidirectionalRenderer(ForwardRenderer):
    """
    Implements the 'Shimmer' logic:
    Only activate wormholes that connect the Light Source to the Eye.
    """
    def __init__(self, width=800, height=600, device='cuda'):
        super().__init__(width, height, device=device)
        self.wormhole_cache = None
        
    def precompute_wormholes(self, instance: HolographicInstance):
        """
        Ask the Front Sirens where they are looking.
        """
        print("Front Sirens are scanning the horizon...")
        self.wormhole_cache = instance.model.analyze_wormholes()
        # Transform to World Space
        # Note: This assumes the instance is static for the duration of the cache
        # If the object rotates, we need to re-transform
        
        # Local -> World
        w_pos, w_dir = instance.local_to_world(
            self.wormhole_cache['positions'],
            self.wormhole_cache['directions']
        )
        self.wormhole_cache['world_positions'] = w_pos
        self.wormhole_cache['world_directions'] = w_dir
        print(f"Mapped {len(w_pos)} wormhole exits.")
        
    def render_with_shimmer(self, instance: HolographicInstance, camera_pos: torch.Tensor, light_quanta: LightQuanta):
        """
        Render using the Bidirectional Handshake.
        """
        if self.wormhole_cache is None:
            self.precompute_wormholes(instance)
            
        # 1. The Shimmer (Eye Pass)
        # Which wormholes are pointing at the camera?
        # Vector from Wormhole Exit to Camera
        to_camera = camera_pos - self.wormhole_cache['world_positions']
        dist_to_camera = to_camera.norm(dim=1, keepdim=True)
        dir_to_camera = to_camera / (dist_to_camera + 1e-8)
        
        # Alignment: Dot product between Wormhole Exit Dir and Direction to Camera
        # We want them to be aligned (Wormhole spitting light AT the camera)
        alignment = (self.wormhole_cache['world_directions'] * dir_to_camera).sum(dim=1)
        
        # Threshold: "Seeing a shimmer"
        # Only keep wormholes that point roughly at the camera (e.g., > 0.9 cosine similarity)
        # Or use a soft weight
        shimmer_mask = alignment > 0.95 # ~18 degree cone
        active_indices = torch.nonzero(shimmer_mask).squeeze()
        
        if len(active_indices.shape) == 0 or active_indices.shape[0] == 0:
            print("No wormholes see the eye.")
            return None
            
        print(f"Eye Shimmer activated {len(active_indices)} / {len(shimmer_mask)} wormholes.")
        
        # 2. The Light Pass (Dwarf Pass)
        # We only care about the input light that activates THESE specific wormholes.
        # This is tricky: The Hopfield layer is usually "All-to-All".
        # But we can mask the attention mechanism!
        
        # We need to modify the model forward pass to accept an 'attention_mask'
        # or we can just run the full forward pass and filter the output?
        # Running full forward is O(N_rays).
        # We want O(N_active_wormholes).
        
        # Optimization:
        # Instead of running the full model on all light rays, we can:
        # a) Run the Trunk (Encoder) on all rays -> Latent Queries.
        # b) Compute Attention against ALL Keys.
        # c) MASK the Attention Matrix to only allow columns corresponding to 'active_indices'.
        # d) If a ray doesn't activate any 'active' wormhole, discard it.
        
        # For this demo, let's do the "Filter Output" approach first to prove correctness,
        # then we can optimize the "Filter Input" later.
        
        # ... Actually, the user said "pass it... if and only if".
        # This implies we should filter BEFORE the full decode.
        
        # Let's use the standard process_hologram but filter the result based on the shimmer mask?
        # No, that's just culling.
        
        # Let's implement the "Attention Masking" approach.
        # We need to access the internal attention weights.
        
        # 1. Transform Light to Local
        local_quanta = instance.world_to_local(light_quanta)
        
        # 2. Run Model with "Shimmer Constraint"
        # We'll do this manually using the model's components
        
        # A. Encode Input
        x_in = torch.cat([
            local_quanta.positions, 
            local_quanta.directions, 
            local_quanta.wavelengths, 
            local_quanta.polarizations
        ], dim=1)
        latent_in = instance.model.trunk(x_in)
        
        # B. Hopfield Query
        # We want to see which rays activate the 'active_indices'
        # Energy = beta * Q @ K.T
        # We only care about K[active_indices]
        
        keys = instance.model.hopfield.keys # [NumPatterns, Dim]
        active_keys = keys[active_indices] # [NumActive, Dim]
        
        # Q: [NumRays, Dim]
        # K_active: [NumActive, Dim]
        # Energy: [NumRays, NumActive]
        energy = instance.model.hopfield.beta * torch.matmul(latent_in, active_keys.T)
        
        # We need to know if a ray *strongly* activates any of these.
        # Usually Softmax is over ALL patterns.
        # If we only check these, we might get false positives (maybe it prefers a non-active pattern).
        # So we should compute full attention, then check the weight on active indices.
        
        # Full Attention
        # This is the expensive part we wanted to avoid, but for now let's do it.
        full_energy = instance.model.hopfield.beta * torch.matmul(latent_in, keys.T)
        attn = torch.softmax(full_energy, dim=1) # [NumRays, NumPatterns]
        
        # Sum of attention on active wormholes
        relevant_attention = attn[:, active_indices].sum(dim=1)
        
        # Filter Rays
        # Keep rays that contribute > 1% to the active wormholes
        ray_mask = relevant_attention > 0.01
        
        kept_rays = torch.nonzero(ray_mask).squeeze()
        if len(kept_rays.shape) == 0 or kept_rays.shape[0] == 0:
            print("No light rays connect to the active wormholes.")
            return None
            
        print(f"Light Source connects with {len(kept_rays)} rays (via Shimmer).")
        
        # C. Decode ONLY the kept rays
        # And we can even optimize the Hopfield retrieval to only use active patterns?
        # For correctness, we should use the full retrieval for the kept rays, 
        # because they might also be pulling from non-active patterns (blending).
        # But the user said "pass it... if and only if".
        
        # Let's just finish the standard forward pass for the kept rays.
        # This saves the Decoder cost for 90% of the rays!
        
        # Filter inputs
        filtered_latent = latent_in[kept_rays]
        
        # Retrieve Memory (Standard)
        latent_memory = instance.model.hopfield(filtered_latent)
        latent_out = filtered_latent + latent_memory
        
        # Decode
        out = instance.model.head(latent_out)
        
        # Split & Process Output (Standard)
        pred_origins = out[:, :3]
        pred_dirs = out[:, 3:6]
        pred_omega = out[:, 6:7]
        pred_pol = out[:, 7:10]
        pred_opl = out[:, 10:11]
        pred_amp = out[:, 11:12]
        
        pred_omega = torch.nn.functional.softplus(pred_omega)
        pred_opl = torch.nn.functional.softplus(pred_opl)
        pred_amp = torch.sigmoid(pred_amp)
        pred_dirs = pred_dirs / (torch.norm(pred_dirs, dim=1, keepdim=True) + 1e-8)
        pred_pol = pred_pol / (torch.norm(pred_pol, dim=1, keepdim=True) + 1e-8)
        
        # Transform back to World
        world_pos, world_dir = instance.local_to_world(pred_origins, pred_dirs)
        
        # Intensity
        # We modulate by the 'relevant_attention' to smooth the transition?
        # Or just standard amplitude.
        out_intensity = local_quanta.intensities[kept_rays] * pred_amp
        
        return LightQuanta(
            world_pos,
            world_dir,
            local_quanta.wavelengths[kept_rays],
            pred_pol,
            out_intensity
        )

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Model
    model = HopfieldRayTransfer3D(hidden_dim=256, num_patterns=1024).to(device)
    model_path = "universal_sphere_nrtf_fullwave.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    potato = HolographicInstance(model, device=device)
    renderer = BidirectionalRenderer(width=800, height=800, device=device)
    
    # Scene
    lamp_pos = torch.tensor([-2.0, 0.0, 2.0], device=device)
    camera_pos = torch.tensor([0.0, 0.0, -3.0], device=device)
    
    # Generate Light (The Dwarf)
    num_rays = 50000
    target_points = torch.randn(num_rays, 3, device=device)
    target_points = target_points / target_points.norm(dim=1, keepdim=True) * potato.radius
    directions = target_points - lamp_pos
    directions = directions / directions.norm(dim=1, keepdim=True)
    
    quanta = LightQuanta(
        target_points,
        directions,
        torch.ones(num_rays, 1, device=device) * 0.55,
        torch.randn(num_rays, 3, device=device),
        torch.ones(num_rays, 1, device=device)
    )
    
    print("\n--- Running Bidirectional Render ---")
    exit_quanta = renderer.render_with_shimmer(potato, camera_pos, quanta)
    
    if exit_quanta:
        print("Rendering final image...")
        renderer.splat_to_camera(exit_quanta, camera_pos, torch.zeros(3, device=device))
        renderer.save_image("bidirectional_shimmer.png")
        print("Saved bidirectional_shimmer.png")

if __name__ == "__main__":
    main()
