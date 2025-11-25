import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional

# ==============================================================================
# 1. CORE DATA STRUCTURES (TENSOR ONTOLOGY)
# ==============================================================================

@dataclass
class WavePacket2D:
    """
    Physical unit of light in 2D. 
    Represents a 'wedge' of light with position, direction, and spread.
    """
    origins: torch.Tensor      # [B, 2] (x, y)
    directions: torch.Tensor   # [B, 2] (Unit vector)
    spread: torch.Tensor       # [B, 1] Angular spread (The 'Wedge')
    wavelengths: torch.Tensor  # [B, 1] Normalized 0.0-1.0 (Red to Blue)
    
    def to(self, device):
        return WavePacket2D(
            self.origins.to(device), self.directions.to(device),
            self.spread.to(device), self.wavelengths.to(device)
        )

@dataclass
class RoutingTensor2D:
    """
    Deterministic output of a physical query.
    """
    next_direction: torch.Tensor     # [B, 2]
    surface_normal: torch.Tensor     # [B, 2]
    geometric_depth: torch.Tensor    # [B, 1]
    hit_mask: torch.Tensor           # [B, 1] Bool
    jacobian: torch.Tensor           # [B, 1] Divergence (Ticket Price)
    
# ==============================================================================
# 2. ANALYTIC PRIMITIVE (THE ORACLE)
# ==============================================================================

class AnalyticCircle2D:
    """
    A 2D glass circle acting as a lens/prism.
    Implements Exact Snell's Law and Jacobian Calculation.
    """
    def __init__(self, center: torch.Tensor, radius: float):
        self.center = center
        self.radius = radius
        # Cauchy equation for dispersion: n(lambda) = A + B/lambda^2
        # Simple linear approx for POC: Red(0)=1.5, Blue(1)=1.55
        self.n_base = 1.5
        self.n_dispersion = 0.05 

    def get_ior(self, wavelengths: torch.Tensor) -> torch.Tensor:
        return self.n_base + self.n_dispersion * wavelengths

    def query_manifold(self, packet: WavePacket2D) -> RoutingTensor2D:
        """
        Ray-Circle Intersection + Snell's Law + Jacobian
        """
        # 1. Geometric Intersection (Quadratic)
        oc = packet.origins - self.center
        a = torch.sum(packet.directions**2, dim=1, keepdim=True)
        b = 2.0 * torch.sum(oc * packet.directions, dim=1, keepdim=True)
        c = torch.sum(oc**2, dim=1, keepdim=True) - self.radius**2
        
        discriminant = b**2 - 4*a*c
        hit_mask = (discriminant >= 0).squeeze()
        
        # Handle misses (inf depth)
        t = (-b - torch.sqrt(torch.abs(discriminant))) / (2*a)
        t[~hit_mask] = float('inf')
        
        hit_points = packet.origins + t * packet.directions
        
        # 2. Surface Physics
        normal = (hit_points - self.center) / self.radius # Outward normal
        # Snell's Law Entry (Air n1=1.0 -> Glass n2)
        n1 = 1.0
        n2 = self.get_ior(packet.wavelengths)
        
        cos_i = -torch.sum(packet.directions * normal, dim=1, keepdim=True)
        sin_i = torch.sqrt(1 - cos_i**2)
        sin_t = (n1 / n2) * sin_i
        
        # Check Total Internal Reflection (TIR) - though rare on entry
        tir = (sin_t > 1.0)
        sin_t[tir] = 0.0 # Clamp for stability
        
        cos_t = torch.sqrt(1 - sin_t**2)
        
        # Refracted Vector (Vector form of Snell's)
        # R = (n1/n2) * I + ((n1/n2)cos_i - cos_t) * N
        eta = n1 / n2
        refracted = eta * packet.directions + (eta * cos_i - cos_t) * normal
        refracted = refracted / torch.norm(refracted, dim=1, keepdim=True)
        
        # 3. The Jacobian (Divergence Calculation) - THE CORE INNOVATION
        # d(theta_t) / d(theta_i) = (n1 cos_i) / (n2 cos_t)
        jacobian = (n1 * cos_i) / (n2 * cos_t)
        
        # Filter invalid rays
        return RoutingTensor2D(
            next_direction=refracted,
            surface_normal=normal,
            geometric_depth=t,
            hit_mask=hit_mask & ~tir.squeeze(),
            jacobian=jacobian
        )

# ==============================================================================
# 3. NEURAL HOLOGRAM (THE STUDENT)
# ==============================================================================

class SIRENLayer(nn.Module):
    """SIREN layer (Sitzmann et al. 2020) with sin(ω₀·x) activation."""
    
    def __init__(self, in_features, out_features, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self.is_first = is_first
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 
                                            1 / self.linear.in_features)
            else:
                bound = np.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)
    
    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class LightNeuralHologram(nn.Module):
    """
    2D SIREN-based hologram with conservative anchor.
    
    Implements user-specified training model:
    - sin(ω₀·x) activations (ω₀=30)
    - 2-3 layers, 32-64 hidden units
    - Conservative δθ_pred ≥ δθ_exact constraint
    """
    
    def __init__(self, in_dim=3, hidden_dim=32, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        
        self.net = nn.Sequential(
            SIRENLayer(in_dim, hidden_dim, omega_0, is_first=True),
            SIRENLayer(hidden_dim, hidden_dim, omega_0),
            SIRENLayer(hidden_dim, hidden_dim, omega_0),
            nn.Linear(hidden_dim, 2)  # [θ_out, δθ]
        )
        
        self.softplus = nn.Softplus()
    
    def forward(self, x, theta_in):
        """
        Args:
            x: [B, 2] - Spatial positions
            theta_in: [B, 1] - Incident angles
        
        Returns:
            dict with 'theta_out': [B, 1] and 'delta_theta': [B, 1]
        """
        inp = torch.cat([x, theta_in], dim=-1)
        out = self.net(inp)
        return {
            'theta_out': out[:, 0:1],
            'delta_theta': self.softplus(out[:, 1:2])  # Enforce ≥0
        }


class NeuralHologram2D(nn.Module):
    """
    Legacy POC implementation - kept for compatibility.
    Compresses the 4D Optical Field (x, y, theta, lambda) -> (theta_out, jacobian)
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SIRENLayer(4, 64, is_first=True),
            SIRENLayer(64, 64),
            SIRENLayer(64, 64),
            nn.Linear(64, 2) # Output: [Angle_Out (radians), Jacobian]
        )
        
    def forward(self, x):
        # Input: [x, y, angle_in, wavelength]
        return self.net(x)

# ==============================================================================
# 4. THE PIPELINE
# ==============================================================================

def train_hologram_2d(T, epochs=500, lr=1e-3, lambda_anchor=0.1, lambda_eikonal=0.0):
    """
    Train LightNeuralHologram with importance-weighted loss and conservative anchor.
    
    Args:
        T: Training set from adaptive_sample_manifold_2d()
        epochs: Number of training iterations
        lr: Learning rate
        lambda_anchor: Weight for conservative anchor constraint (Invariant I₄)
        lambda_eikonal: Weight for eikonal term (optional, set to 0 to disable)
    
    Returns:
        Trained model
    """
    device = T['x'].device
    model = LightNeuralHologram(in_dim=3, hidden_dim=32, omega_0=30.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    losses_history = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        pred = model(T['x'], T['theta_in'])
        
        # Importance-weighted MSE (Theorem 3.1)
        loss_mse_angle = (
            (pred['theta_out'] - T['theta_out_gt'])**2 * T['importance']
        ).mean()
        loss_mse_delta = (
            (pred['delta_theta'] - T['delta_theta_gt'])**2 * T['importance']
        ).mean()
        loss_mse = loss_mse_angle + loss_mse_delta
        
        # Conservative anchor (Invariant I₄)
        # Penalize when δθ_pred < δθ_gt (under-estimation leads to aliasing)
        anchor_violation = torch.relu(T['delta_theta_gt'] - pred['delta_theta'])
        loss_anchor = (anchor_violation**2).mean()
        
        # Eikonal (optional - test if needed for stability)
        loss_eikonal = torch.tensor(0.0, device=device)
        if lambda_eikonal > 0:
            # Create a copy of x that requires grad
            x_grad = T['x'].detach().clone().requires_grad_(True)
            pred_eik = model(x_grad, T['theta_in'])
            grad_x = torch.autograd.grad(
                pred_eik['theta_out'].sum(), x_grad, 
                create_graph=True
            )[0]
            loss_eikonal = ((grad_x.norm(dim=-1) - 1)**2).mean()
        
        # Total loss
        loss = loss_mse + lambda_anchor * loss_anchor + lambda_eikonal * loss_eikonal
        
        loss.backward()
        optimizer.step()
        
        losses_history.append({
            'total': loss.item(),
            'mse': loss_mse.item(),
            'anchor': loss_anchor.item(),
            'eikonal': loss_eikonal.item() if lambda_eikonal > 0 else 0.0
        })
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: L={loss.item():.6f} "
                  f"(MSE={loss_mse.item():.4f}, Anchor={loss_anchor.item():.4f})")
    
    return model, losses_history


def run_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")

    # --- Setup Scene ---
    circle = AnalyticCircle2D(torch.tensor([0.0, 2.0], device=device), radius=1.0)
    
    # Retina (Line segment at y=0, x from -2 to 2)
    retina_width = 4.0
    retina_y = 0.0
    
    # --- Phase 1: Contribution Manifold Discovery (Reverse Tracing) ---
    print("\n[Phase 1] Discovering Contribution Manifold...")
    
    # Dense scan to find what's visible (Simulation of 'Discovery')
    # In real engine, this is sparse. Here we simulate finding the valid subset.
    num_scan_points = 200
    scan_x = torch.linspace(-2, 2, num_scan_points, device=device)
    scan_angles = torch.linspace(np.pi/3, 2*np.pi/3, 50, device=device) # Looking up
    
    # Create grid of all possible rays
    grid_x, grid_a = torch.meshgrid(scan_x, scan_angles, indexing='xy')
    flat_x = grid_x.flatten()
    flat_a = grid_a.flatten()
    
    origins = torch.stack([flat_x, torch.full_like(flat_x, retina_y)], dim=1)
    dirs = torch.stack([torch.cos(flat_a), torch.sin(flat_a)], dim=1)
    
    # Add wavelengths (Batch broadcasting for simplicity - assume white light scan)
    # We just scan with Green (0.5) to find geometry manifold first
    wl = torch.full((len(flat_x), 1), 0.5, device=device)
    
    packet = WavePacket2D(origins, dirs, torch.zeros_like(wl), wl)
    routing = circle.query_manifold(packet)
    
    # FILTER: The Contribution Manifold is ONLY the hits
    manifold_mask = routing.hit_mask
    print(f"  Total Queries: {len(flat_x)}")
    print(f"  Valid Hits (Manifold Size): {manifold_mask.sum().item()}")
    print(f"  Sparsity Ratio: {manifold_mask.sum().item() / len(flat_x):.4f}")
    
    # Prepare Training Data (The 'Distillation Set')
    # We now expand the manifold to include spectral bands
    valid_origins = origins[manifold_mask]
    valid_dirs = dirs[manifold_mask]
    valid_angles = flat_a[manifold_mask]
    
    # Expand for wavelengths [0.0, 0.25, 0.5, 0.75, 1.0]
    bands = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device)
    
    # Repeat geometry for each band
    train_x = valid_origins.repeat_interleave(len(bands), dim=0)
    train_dir_vec = valid_dirs.repeat_interleave(len(bands), dim=0)
    train_angles = valid_angles.repeat_interleave(len(bands), dim=0)
    train_wl = bands.repeat(len(valid_origins)).unsqueeze(1)
    
    # Get Ground Truth Labels
    train_packet = WavePacket2D(train_x, train_dir_vec, torch.zeros_like(train_wl), train_wl)
    gt_routing = circle.query_manifold(train_packet)
    
    # Target: Output Angle and Jacobian
    gt_out_vec = gt_routing.next_direction
    gt_out_angle = torch.atan2(gt_out_vec[:, 1], gt_out_vec[:, 0])
    gt_jacobian = gt_routing.jacobian
    
    # Inputs: [x, y, theta_in, lambda]
    train_inputs = torch.cat([
        train_x, 
        train_angles.unsqueeze(1), 
        train_wl
    ], dim=1)
    
    train_targets = torch.cat([gt_out_angle.unsqueeze(1), gt_jacobian], dim=1)
    
    # --- Phase 3: Holographic Distillation (Training) ---
    print("\n[Phase 3] Training Neural Hologram...")
    hologram = NeuralHologram2D().to(device)
    optimizer = optim.Adam(hologram.parameters(), lr=0.005)
    
    losses = []
    for epoch in range(500):
        optimizer.zero_grad()
        preds = hologram(train_inputs)
        loss = nn.MSELoss()(preds, train_targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch % 100 == 0:
            print(f"  Epoch {epoch}: Loss {loss.item():.6f}")
            
    # --- Phase 5: Plenoptic Query (Rendering) ---
    print("\n[Phase 5] Zero-Ray Rendering & Verification...")
    
    # Let's render a specific "Beam" passing through the lens
    # A beam of white light at x=0, angle=90 deg
    test_x = torch.zeros(5, device=device)
    test_y = torch.zeros(5, device=device)
    test_angle = torch.full((5,), np.pi/2, device=device) # Straight up
    test_wl = bands # 5 bands
    
    test_in = torch.stack([test_x, test_y, test_angle, test_wl], dim=1)
    
    # Query Hologram (No Physics calculations!)
    with torch.no_grad():
        neural_out = hologram(test_in)
        
    pred_angle = neural_out[:, 0]
    pred_jacobian = neural_out[:, 1]
    
    # Verify dispersion (Blue should bend differently than Red)
    print("  Spectral Dispersion Check (Neural Output):")
    for i in range(5):
        print(f"    Band {i} (wl={test_wl[i].item():.1f}): OutAngle={np.degrees(pred_angle[i].item()):.2f}°, Jacobian={pred_jacobian[i].item():.3f}")
        
    # --- Visualization ---
    plot_results(circle, train_x.cpu(), train_dir_vec.cpu(), gt_out_vec.cpu(), device)

def plot_results(circle, origins, dirs_in, dirs_out, device):
    plt.figure(figsize=(10, 10))
    
    # Draw Circle
    theta = np.linspace(0, 2*np.pi, 100)
    cx, cy = circle.center.cpu().numpy()
    r = circle.radius
    plt.plot(cx + r*np.cos(theta), cy + r*np.sin(theta), 'k-', linewidth=2, label='Glass Primitive')
    
    # Draw a subset of rays (Ground Truth)
    # Just draw every 50th ray to avoid clutter
    step = 50
    ox = origins[::step, 0].numpy()
    oy = origins[::step, 1].numpy()
    dx = dirs_in[::step, 0].numpy()
    dy = dirs_in[::step, 1].numpy()
    
    # Draw incoming
    plt.quiver(ox, oy, dx, dy, color='g', scale=20, alpha=0.5, label='In Rays (Manifold)')
    
    # Draw outgoing (refracted)
    # Calculate hit points approx
    # Simple viz logic: draw lines from hit points
    # We know hit points roughly for visualization
    hit_x = ox + 2.0 * dx # Roughly where they hit circle
    hit_y = oy + 2.0 * dy 
    
    dout_x = dirs_out[::step, 0].numpy()
    dout_y = dirs_out[::step, 1].numpy()
    
    plt.quiver(hit_x, hit_y, dout_x, dout_y, color='b', scale=20, alpha=0.5, label='Refracted (GT)')
    
    plt.xlim(-2.5, 2.5)
    plt.ylim(-0.5, 4.5)
    plt.gca().set_aspect('equal')
    plt.legend()
    plt.title("2D Manifold-Based Holographic Distillation")
    plt.grid(True, alpha=0.3)
    plt.savefig('manifold_poc.png')
    print("\nVisualization saved to manifold_poc.png")

if __name__ == "__main__":
    run_pipeline()