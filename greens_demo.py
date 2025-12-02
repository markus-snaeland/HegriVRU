import torch
import numpy as np
import matplotlib.pyplot as plt

def greens_demo():
    """
    Demonstrates free-space Green's function propagation.
    Synthesizes a source field on a 2D patch and propagates it to a parallel observation plane.
    """
    print("Running Green's Function Demo...")
    
    # Parameters
    wavelength = 0.5e-6  # 500 nm
    k = 2 * np.pi / wavelength
    N = 128  # Source grid size
    L = 20e-6  # Source size (20 microns)
    z_obs = 50e-6  # Observation distance (50 microns)
    
    # Source Plane (z=0)
    x = torch.linspace(-L/2, L/2, N)
    y = torch.linspace(-L/2, L/2, N)
    X, Y = torch.meshgrid(x, y, indexing='xy')
    
    # Synthetic J (Gaussian envelope with random phase)
    # Represents a complex field on the boundary
    sigma = L / 6
    amplitude = torch.exp(-(X**2 + Y**2) / (2 * sigma**2))
    
    # Add some structure to the phase (e.g., a vortex or random)
    # Let's do a random phase to simulate a scattering surface
    torch.manual_seed(42)
    phase = torch.rand_like(amplitude) * 2 * np.pi
    
    # J = Amplitude * exp(i * phase)
    J = amplitude * torch.exp(1j * phase)
    
    # Plot Source Magnitude
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(torch.abs(J).numpy(), extent=[-L/2*1e6, L/2*1e6, -L/2*1e6, L/2*1e6], cmap='inferno')
    plt.colorbar(label='Magnitude')
    plt.title('Source Current |J| (z=0)')
    plt.xlabel('x (µm)')
    plt.ylabel('y (µm)')
    
    plt.subplot(1, 2, 2)
    plt.imshow(torch.angle(J).numpy(), extent=[-L/2*1e6, L/2*1e6, -L/2*1e6, L/2*1e6], cmap='twilight')
    plt.colorbar(label='Phase (rad)')
    plt.title('Source Phase (z=0)')
    plt.xlabel('x (µm)')
    plt.ylabel('y (µm)')
    
    plt.tight_layout()
    plt.savefig('greens_source_magnitude.png', dpi=150)
    print("  ✓ Saved: greens_source_magnitude.png")
    plt.close()
    
    # Observation Plane (Sensor)
    # Same resolution for visualization
    obs_X = X
    obs_Y = Y
    obs_Z = torch.full_like(X, z_obs)
    
    # Propagation (Vectorized Green's Function)
    # E(r) = Sum [ J(r') * exp(ikR)/4piR * dS ]
    
    # Flatten source
    src_x = X.flatten()
    src_y = Y.flatten()
    src_z = torch.zeros_like(src_x)
    src_J = J.flatten()
    dS = (L/N)**2
    
    # Flatten sensor
    sens_x = obs_X.flatten()
    sens_y = obs_Y.flatten()
    sens_z = obs_Z.flatten()
    
    print(f"  Propagating {N*N} source points to {N*N} sensor points...")
    
    E_field = torch.zeros_like(sens_x, dtype=torch.complex64)
    
    # Process in chunks to manage memory
    # Matrix size if full: (N^2, N^2) = (16384, 16384) -> 268 million complex64 -> ~2GB RAM.
    # We'll chunk the sensor points.
    chunk_size = 1024
    num_sensors = len(sens_x)
    
    for i in range(0, num_sensors, chunk_size):
        end = min(i + chunk_size, num_sensors)
        
        # Sensor points in this chunk [Chunk, 1]
        sx = sens_x[i:end].unsqueeze(1)
        sy = sens_y[i:end].unsqueeze(1)
        sz = sens_z[i:end].unsqueeze(1)
        
        # Source points [1, NumSource]
        tx = src_x.unsqueeze(0)
        ty = src_y.unsqueeze(0)
        tz = src_z.unsqueeze(0)
        
        # Distance R
        # R = sqrt((sx-tx)^2 + ...)
        R = torch.sqrt((sx - tx)**2 + (sy - ty)**2 + (sz - tz)**2)
        
        # Green's Function: exp(ikR) / (4pi R)
        # Avoid division by zero (though z_obs > 0 ensures R > 0)
        G = torch.exp(1j * k * R) / (4 * np.pi * R)
        
        # Integration: Sum(G * J * dS)
        # J is [NumSource]
        # We broadcast J to [1, NumSource]
        contribution = torch.sum(G * src_J.unsqueeze(0) * dS, dim=1)
        E_field[i:end] = contribution
        
        if i % (chunk_size * 4) == 0:
            print(f"    Processed {i}/{num_sensors} pixels...")
            
    # Reshape and Plot
    E_field = E_field.reshape(N, N)
    Intensity = torch.abs(E_field)**2
    
    plt.figure(figsize=(6, 5))
    plt.imshow(Intensity.numpy(), extent=[-L/2*1e6, L/2*1e6, -L/2*1e6, L/2*1e6], cmap='inferno')
    plt.colorbar(label='Intensity')
    plt.title(f'Propagated Field Intensity at z={z_obs*1e6:.1f}µm')
    plt.xlabel('x (µm)')
    plt.ylabel('y (µm)')
    plt.savefig('greens_propagated_intensity.png', dpi=150)
    print("  ✓ Saved: greens_propagated_intensity.png")
    plt.close()
    print("Demo Complete.")

if __name__ == "__main__":
    greens_demo()
