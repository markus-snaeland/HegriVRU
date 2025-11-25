"""
Gradient Verification Script
============================

Verifies that the analytic RetinalSensor provides differentiable gradients
w.r.t. geometric parameters, unlike the discrete PlanarDetector.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.primitives.retinal_sensor import RetinalSensor
from src.manifold_engine.core.data_structures import WavePacket3D

def test_gradient_flow():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running gradient check on {device}")
    
    # 1. Setup Parameter (e.g., Sensor Position)
    # We want to optimize this.
    sensor_z = torch.tensor(10.0, device=device, requires_grad=True)
    
    # 2. Create Sensor dependent on parameter
    # Origin = (0, 0, z)
    # We stack tensors to create the origin vector
    # This preserves the computational graph connected to sensor_z
    origin = torch.stack([torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), sensor_z])
    
    # Create sensor with this origin
    # RetinalSensor constructor now handles tensors correctly without detaching
    sensor = RetinalSensor(
        origin=origin,
        normal=(0, 0, -1),
        up=(0, 1, 0),
        resolution=(4, 4), # Small for debug
        physical_size=(2.0, 2.0),
        device=device
    )
    
    # 3. Create Ray Bundle (Gaussian Beam)
    # Single ray along Z axis
    origins = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    directions = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    
    packet = WavePacket3D(
        origins=origins,
        directions=directions,
        spread_omega=torch.tensor([[0.01]], device=device), # Divergent beam
        wavelengths=torch.tensor([[0.55]], device=device),
        optical_depth=torch.zeros((1,1), device=device),
        phase=torch.zeros((1,1), device=device),
        amplitude=torch.ones((1,1), device=device),
        coherence_mask=torch.ones((1,1), device=device),
        lumen_accum=torch.ones((1,1), device=device),
        lumen_threshold=1e-4,
        device=device
    )
    
    # 4. Capture
    sensor.capture(packet)
    image = sensor.get_image() # [H, W, 3]
    
    # 5. Compute Loss
    # Sum of energy.
    # If we move the sensor Z, the beam spreads (sigma increases).
    # Total energy on finite sensor should decrease as beam overfills sensor?
    # Or just change distribution.
    # Let's use sum of center pixel to be sensitive.
    
    center_pixel = image[2, 2, 1] # Green channel center
    loss = center_pixel
    
    # 6. Backward
    loss.backward()
    
    print(f"Sensor Z: {sensor_z.item():.4f}")
    print(f"Center Pixel Energy: {loss.item():.4f}")
    print(f"Gradient dEnergy/dZ: {sensor_z.grad}")
    
    if sensor_z.grad is not None and sensor_z.grad.abs() > 0:
        print("✅ SUCCESS: Gradient flows through analytic integration.")
    else:
        print("❌ FAILURE: Gradient is zero or None.")

if __name__ == "__main__":
    test_gradient_flow()
