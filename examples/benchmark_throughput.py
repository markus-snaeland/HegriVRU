import torch
import time
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.manifold_engine.distillery.neural_hologram import HopfieldRayTransfer3D
from src.manifold_engine.distillery.forward_renderer import HolographicInstance, LightQuanta, ForwardRenderer

def benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Benchmark on: {device}")
    
    # 1. Setup Model
    model = HopfieldRayTransfer3D(hidden_dim=256, num_patterns=1024).to(device)
    model.eval()
    
    # 2. Setup Scene
    potato = HolographicInstance(model, device=device)
    renderer = ForwardRenderer(width=1920, height=1080, device=device)
    
    # 3. Benchmark Configurations
    batch_sizes = [10_000, 100_000, 1_000_000]
    
    print("\n--- Phase 1: The 'Lightworm' Transport (Physics Inference) ---")
    print("Calculating how light travels through the wormhole (Independent of Camera)")
    
    exit_quanta_cache = {}
    
    for N in batch_sizes:
        # Generate random input batch
        pos = torch.randn(N, 3, device=device)
        dir = torch.randn(N, 3, device=device)
        wave = torch.rand(N, 1, device=device)
        pol = torch.randn(N, 3, device=device)
        
        # Warmup
        with torch.no_grad():
            model(pos, dir, wave, pol)
            
        # Timing
        torch.cuda.synchronize() if device.type == 'cuda' else None
        start_time = time.time()
        
        with torch.no_grad():
            # This is the "Heavy Lift" - solving the volume
            out_pos, out_dir, _, out_pol, _, out_amp = model(pos, dir, wave, pol)
            
        torch.cuda.synchronize() if device.type == 'cuda' else None
        end_time = time.time()
        
        duration = end_time - start_time
        rps = N / duration
        
        print(f"Batch Size: {N:9,} rays | Time: {duration*1000:6.2f} ms | Throughput: {rps/1e6:6.2f} M Rays/sec")
        
        # Cache the largest batch for Phase 2
        if N == max(batch_sizes):
            exit_quanta_cache[N] = LightQuanta(
                out_pos, out_dir, wave, out_pol, out_amp
            )

    print("\n--- Phase 2: The 'Eye Opens' (Camera Projection) ---")
    print("Projecting the ALREADY CALCULATED light field to the screen (View Dependent)")
    
    N = max(batch_sizes)
    quanta = exit_quanta_cache[N]
    camera_pos = torch.tensor([0.0, 0.0, -5.0], device=device)
    camera_lookat = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    # Warmup
    renderer.clear_image()
    renderer.splat_to_camera(quanta, camera_pos, camera_lookat)
    
    # Timing
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start_time = time.time()
    
    renderer.clear_image()
    renderer.splat_to_camera(quanta, camera_pos, camera_lookat)
    
    torch.cuda.synchronize() if device.type == 'cuda' else None
    end_time = time.time()
    
    duration = end_time - start_time
    fps = 1.0 / duration
    
    print(f"Projecting {N:,} rays to 1080p | Time: {duration*1000:6.2f} ms | FPS: {fps:6.2f}")
    
    print("\n--- Conclusion ---")
    print(f"Total Latency (Transport + Projection): {(duration + (N / rps))*1000:.2f} ms")
    print("Note: If the light source doesn't move, Transport cost is ZERO for subsequent frames.")

if __name__ == "__main__":
    benchmark()
