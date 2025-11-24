"""
HegriVRU Interactive Visualization

Real-time visualization of the complete pipeline:
1. 2D scene cross-section (circle primitive)
2. Sensor positions and cone coverage
3. Manifold discovery (sparse point cloud)
4. Neural hologram training progress
5. Side-by-side oracle vs hologram comparison
6. Interactive ray queries

Uses matplotlib for visualization with interactive controls.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.widgets import Button, Slider
import matplotlib.animation as animation
from typing import Dict, Tuple, Optional

from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.discovery.manifold_2d import discover_manifold_backward
from HegriVRU.training.oracle_training import train_neural_hologram
from HegriVRU.core.contracts import OracleQuery


class HegriVRUVisualizer:
    """Interactive visualization of the complete HegriVRU pipeline."""
    
    def __init__(self):
        # Create figure with subplots
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.suptitle('HegriVRU Interactive Visualization', fontsize=16, fontweight='bold')
        
        # Layout: 2 rows, 3 columns
        # Row 1: Scene | Manifold Discovery | Training Progress
        # Row 2: Oracle Output | Hologram Output | Comparison
        
        self.ax_scene = plt.subplot(2, 3, 1)
        self.ax_manifold = plt.subplot(2, 3, 2)
        self.ax_training = plt.subplot(2, 3, 3)
        self.ax_oracle = plt.subplot(2, 3, 4)
        self.ax_hologram = plt.subplot(2, 3, 5)
        self.ax_comparison = plt.subplot(2, 3, 6)
        
        # Pipeline components
        self.primitive = None
        self.oracle = None
        self.hologram = None
        self.manifold = None
        self.training_metrics = None
        
        # Visualization state
        self.query_point = np.array([0.0, 0.5])
        self.query_direction = np.array([0.0, 1.0])
        
        # Initialize
        self.setup_scene()
        
    def setup_scene(self):
        """Initialize the scene with primitive and oracle."""
        print("🎨 Setting up scene...")
        
        # Create primitive
        self.primitive = AnalyticCircle2D(
            center=[0.0, 2.0],
            radius=1.0,
            ior=1.5
        )
        
        # Create oracle
        self.oracle = AnalyticSnellOracle2D(self.primitive)
        
        print("✓ Scene ready")
        
    def visualize_scene(self):
        """Visualize the 2D scene cross-section."""
        self.ax_scene.clear()
        self.ax_scene.set_title('Scene: 2D Cross-Section', fontweight='bold')
        self.ax_scene.set_xlabel('X Position (μm)')
        self.ax_scene.set_ylabel('Y Position (μm)')
        self.ax_scene.set_aspect('equal')
        self.ax_scene.grid(True, alpha=0.3)
        
        # Draw circle primitive
        circle_patch = Circle(
            self.primitive.center.cpu().numpy(),
            self.primitive.radius.cpu().numpy(),
            fill=True,
            color='lightblue',
            alpha=0.3,
            edgecolor='blue',
            linewidth=2,
            label=f'Circle (IOR={self.primitive.ior.item():.1f})'
        )
        self.ax_scene.add_patch(circle_patch)
        
        # Draw coordinate axes
        self.ax_scene.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax_scene.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        
        # Set limits
        self.ax_scene.set_xlim(-3, 3)
        self.ax_scene.set_ylim(-0.5, 4.5)
        
        # Add legend
        self.ax_scene.legend(loc='upper right')
        
        # Add annotations
        cx, cy = self.primitive.center.cpu().numpy()
        self.ax_scene.annotate(
            f'Center: ({cx:.1f}, {cy:.1f})\nRadius: {self.primitive.radius.item():.1f}',
            xy=(cx, cy),
            xytext=(cx + 1.5, cy),
            fontsize=9,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3),
            arrowprops=dict(arrowstyle='->', color='blue')
        )
        
    def discover_and_visualize_manifold(self, num_sensors=4):
        """Discover manifold and visualize the sparse points."""
        print(f"\n🔍 Discovering manifold with {num_sensors} sensors...")
        
        # Setup sensors
        if num_sensors == 4:
            sensor_positions = torch.tensor([
                [0.0, 0.0],
                [1.5, 0.0],
                [-1.5, 0.0],
                [0.0, -0.5],
            ])
            sensor_directions = torch.tensor([
                [0.0, 1.0],
                [-0.6, 0.8],
                [0.6, 0.8],
                [0.0, 1.0],
            ])
        else:
            # Circular arrangement
            angles = np.linspace(0, 2*np.pi, num_sensors, endpoint=False)
            sensor_positions = torch.tensor([
                [1.5 * np.cos(a), 1.5 * np.sin(a) - 0.5]
                for a in angles
            ])
            sensor_directions = -sensor_positions.clone()
        
        sensor_directions = sensor_directions / sensor_directions.norm(dim=1, keepdim=True)
        
        # Discover manifold
        self.manifold = discover_manifold_backward(
            oracle=self.oracle,
            sensor_positions=sensor_positions,
            sensor_directions=sensor_directions,
            wavelength=0.5,
            epsilon=0.001,
            max_distance=5.0,
            num_samples=150,
            cone_angle=0.15,
            num_rays_per_cone=12
        )
        
        M = self.manifold['positions'].shape[0]
        print(f"✓ Discovered {M} manifold points (sparsity: {self.manifold['sparsity']:.3f})")
        
        # Visualize on scene
        self.visualize_scene()
        
        # Add sensors
        sensor_pos_np = sensor_positions.cpu().numpy()
        sensor_dir_np = sensor_directions.cpu().numpy()
        
        for i in range(len(sensor_positions)):
            # Sensor position
            self.ax_scene.plot(
                sensor_pos_np[i, 0],
                sensor_pos_np[i, 1],
                'ro',
                markersize=8,
                label='Sensor' if i == 0 else ''
            )
            
            # Sensor direction cone
            cone_length = 0.5
            arrow = FancyArrowPatch(
                (sensor_pos_np[i, 0], sensor_pos_np[i, 1]),
                (sensor_pos_np[i, 0] + cone_length * sensor_dir_np[i, 0],
                 sensor_pos_np[i, 1] + cone_length * sensor_dir_np[i, 1]),
                arrowstyle='->,head_width=0.3,head_length=0.3',
                color='red',
                linewidth=2,
                alpha=0.7
            )
            self.ax_scene.add_patch(arrow)
        
        # Visualize manifold points
        self.ax_manifold.clear()
        self.ax_manifold.set_title(f'Manifold Discovery: M^ε ({M} points)', fontweight='bold')
        self.ax_manifold.set_xlabel('X Position (μm)')
        self.ax_manifold.set_ylabel('Y Position (μm)')
        self.ax_manifold.set_aspect('equal')
        self.ax_manifold.grid(True, alpha=0.3)
        
        # Draw circle outline
        circle_patch = Circle(
            self.primitive.center.cpu().numpy(),
            self.primitive.radius.cpu().numpy(),
            fill=False,
            edgecolor='blue',
            linewidth=1,
            linestyle='--',
            alpha=0.5
        )
        self.ax_manifold.add_patch(circle_patch)
        
        # Plot manifold points colored by importance
        manifold_pos = self.manifold['positions'].cpu().numpy()
        importance = self.manifold['importance'].cpu().numpy().flatten()
        
        scatter = self.ax_manifold.scatter(
            manifold_pos[:, 0],
            manifold_pos[:, 1],
            c=importance,
            s=10,
            cmap='viridis',
            alpha=0.6,
            label='Manifold points'
        )
        
        # Colorbar for importance
        cbar = plt.colorbar(scatter, ax=self.ax_manifold)
        cbar.set_label('Importance (δΩ)', rotation=270, labelpad=15)
        
        # Plot sensors
        self.ax_manifold.plot(
            sensor_pos_np[:, 0],
            sensor_pos_np[:, 1],
            'r^',
            markersize=10,
            label='Sensors'
        )
        
        self.ax_manifold.set_xlim(-3, 3)
        self.ax_manifold.set_ylim(-0.5, 4.5)
        self.ax_manifold.legend(loc='upper right')
        
        # Add stats text
        stats_text = (
            f"Sparsity: {self.manifold['sparsity']:.3f}\n"
            f"Queries: {self.manifold['num_queries']}\n"
            f"Points: {M}"
        )
        self.ax_manifold.text(
            0.02, 0.98, stats_text,
            transform=self.ax_manifold.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=9
        )
        
    def train_and_visualize(self, num_epochs=500):
        """Train neural hologram and visualize progress."""
        print(f"\n🧠 Training neural hologram for {num_epochs} epochs...")
        
        self.hologram, self.training_metrics = train_neural_hologram(
            manifold=self.manifold,
            oracle=self.oracle,
            num_epochs=num_epochs,
            learning_rate=1e-4,
            batch_size=128,
            hidden_dim=256,
            num_layers=5,
            target_psnr=50.0,
            verbose=True
        )
        
        print(f"✓ Training complete: {self.training_metrics['best_psnr']:.2f} dB")
        
        # Visualize training curves
        self.ax_training.clear()
        self.ax_training.set_title('Training Progress', fontweight='bold')
        self.ax_training.set_xlabel('Epoch')
        self.ax_training.set_ylabel('Loss / PSNR', color='tab:blue')
        
        epochs = range(len(self.training_metrics['train_loss']))
        
        # Plot PSNR
        ax2 = self.ax_training.twinx()
        ax2.plot(
            epochs,
            self.training_metrics['test_psnr'],
            'g-',
            linewidth=2,
            label='Test PSNR'
        )
        ax2.axhline(
            y=50,
            color='r',
            linestyle='--',
            linewidth=1,
            label='Retirement Threshold (50dB)'
        )
        ax2.set_ylabel('PSNR (dB)', color='g')
        ax2.tick_params(axis='y', labelcolor='g')
        ax2.legend(loc='lower right')
        ax2.grid(True, alpha=0.3)
        
        # Add final stats
        stats_text = (
            f"Best PSNR: {self.training_metrics['best_psnr']:.2f} dB\n"
            f"Epoch: {self.training_metrics['best_epoch']}\n"
            f"Retirement Ready: {self.training_metrics['best_psnr'] >= 50.0}"
        )
        self.ax_training.text(
            0.02, 0.98, stats_text,
            transform=self.ax_training.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
            fontsize=9
        )
        
    def compare_outputs(self, test_point=None, test_direction=None):
        """Compare oracle vs hologram on a test query."""
        if test_point is None:
            test_point = self.query_point
        if test_direction is None:
            test_direction = self.query_direction
            
        # Normalize direction
        test_direction = test_direction / np.linalg.norm(test_direction)
        
        # Convert to tensors
        pos_tensor = torch.tensor([test_point], dtype=torch.float32)
        dir_tensor = torch.tensor([test_direction], dtype=torch.float32)
        wl_tensor = torch.tensor([[0.5]], dtype=torch.float32)
        
        # Query oracle
        query = OracleQuery(
            positions=pos_tensor,
            directions=dir_tensor,
            wavelengths=wl_tensor
        )
        oracle_response = self.oracle.query_routing(query)
        
        # Query hologram
        self.hologram.eval()
        with torch.no_grad():
            holo_dir, holo_omega = self.hologram(pos_tensor, dir_tensor, wl_tensor)
        
        # Visualize oracle output
        self.visualize_single_output(
            self.ax_oracle,
            'Oracle (Ground Truth)',
            test_point,
            test_direction,
            oracle_response.next_direction[0].cpu().numpy(),
            oracle_response.delta_omega[0].item(),
            oracle_response.hit_mask[0].item(),
            'blue'
        )
        
        # Visualize hologram output
        self.visualize_single_output(
            self.ax_hologram,
            'Neural Hologram (H_θ)',
            test_point,
            test_direction,
            holo_dir[0].cpu().numpy(),
            holo_omega[0].item(),
            oracle_response.hit_mask[0].item(),  # Use oracle's hit detection
            'green'
        )
        
        # Comparison metrics
        self.visualize_comparison(
            test_point,
            test_direction,
            oracle_response,
            holo_dir,
            holo_omega
        )
        
    def visualize_single_output(self, ax, title, pos, in_dir, out_dir, delta_omega, hit, color):
        """Visualize a single query result."""
        ax.clear()
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('X Position (μm)')
        ax.set_ylabel('Y Position (μm)')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # Draw circle
        circle_patch = Circle(
            self.primitive.center.cpu().numpy(),
            self.primitive.radius.cpu().numpy(),
            fill=True,
            color='lightblue',
            alpha=0.2,
            edgecolor='blue',
            linewidth=1
        )
        ax.add_patch(circle_patch)
        
        # Draw query point
        ax.plot(pos[0], pos[1], 'ko', markersize=8, label='Query Point')
        
        if hit:
            # Trace ray to find intersection
            t_vals = np.linspace(0, 5, 100)
            ray_points = pos[np.newaxis, :] + t_vals[:, np.newaxis] * in_dir[np.newaxis, :]
            
            # Find approximate intersection
            center = self.primitive.center.cpu().numpy()
            radius = self.primitive.radius.cpu().numpy()
            distances = np.linalg.norm(ray_points - center, axis=1)
            hit_idx = np.argmin(np.abs(distances - radius))
            hit_point = ray_points[hit_idx]
            
            # Draw incident ray
            ax.plot([pos[0], hit_point[0]], [pos[1], hit_point[1]], 
                   'r-', linewidth=2, label='Incident Ray')
            
            # Draw refracted ray
            refract_end = hit_point + 1.5 * out_dir
            ax.plot([hit_point[0], refract_end[0]], [hit_point[1], refract_end[1]],
                   '-', color=color, linewidth=2, label='Refracted Ray')
            
            # Draw normal at hit point
            normal = (hit_point - center) / radius
            normal_end = hit_point + 0.5 * normal
            ax.plot([hit_point[0], normal_end[0]], [hit_point[1], normal_end[1]],
                   'k--', linewidth=1, alpha=0.5, label='Surface Normal')
            
            # Annotations
            ax.plot(hit_point[0], hit_point[1], 'go', markersize=6)
            
            info_text = f"δΩ = {delta_omega:.4f}\nHit: Yes"
        else:
            # No hit - just show incident ray
            ray_end = pos + 3 * in_dir
            ax.plot([pos[0], ray_end[0]], [pos[1], ray_end[1]], 
                   'r--', linewidth=1, alpha=0.5, label='Ray (miss)')
            info_text = "Hit: No"
        
        ax.set_xlim(-3, 3)
        ax.set_ylim(-0.5, 4.5)
        ax.legend(loc='upper right', fontsize=8)
        
        # Add info box
        ax.text(
            0.02, 0.02, info_text,
            transform=ax.transAxes,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=9
        )
        
    def visualize_comparison(self, pos, in_dir, oracle_resp, holo_dir, holo_omega):
        """Visualize comparison metrics between oracle and hologram."""
        self.ax_comparison.clear()
        self.ax_comparison.set_title('Oracle vs Hologram Comparison', fontweight='bold')
        self.ax_comparison.axis('off')
        
        # Compute metrics
        if oracle_resp.hit_mask[0].item():
            oracle_dir = oracle_resp.next_direction[0].cpu().numpy()
            holo_dir_np = holo_dir[0].cpu().numpy()
            
            # Angular error
            cos_angle = np.dot(oracle_dir, holo_dir_np)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angular_error = np.arccos(cos_angle) * 180 / np.pi
            
            # Direction error (Euclidean)
            dir_error = np.linalg.norm(oracle_dir - holo_dir_np)
            
            # Delta omega error
            oracle_omega = oracle_resp.delta_omega[0].item()
            holo_omega_val = holo_omega[0].item()
            omega_error = abs(oracle_omega - holo_omega_val)
            omega_rel_error = omega_error / (abs(oracle_omega) + 1e-8) * 100
            
            # Create comparison table
            metrics_text = "Comparison Metrics:\n" + "="*40 + "\n\n"
            metrics_text += f"{'Metric':<25} {'Oracle':<12} {'Hologram':<12} {'Error':<12}\n"
            metrics_text += "-"*40 + "\n"
            metrics_text += f"{'Direction X':<25} {oracle_dir[0]:>11.4f} {holo_dir_np[0]:>11.4f} {abs(oracle_dir[0]-holo_dir_np[0]):>11.6f}\n"
            metrics_text += f"{'Direction Y':<25} {oracle_dir[1]:>11.4f} {holo_dir_np[1]:>11.4f} {abs(oracle_dir[1]-holo_dir_np[1]):>11.6f}\n"
            metrics_text += f"{'Delta Omega (δΩ)':<25} {oracle_omega:>11.4f} {holo_omega_val:>11.4f} {omega_error:>11.6f}\n"
            metrics_text += "\n" + "-"*40 + "\n"
            metrics_text += f"Angular Error:     {angular_error:.4f}°\n"
            metrics_text += f"Direction L2:      {dir_error:.6f}\n"
            metrics_text += f"Omega Error:       {omega_rel_error:.2f}%\n"
            
            # Color code based on quality
            if angular_error < 0.5 and omega_rel_error < 1.0:
                color = 'lightgreen'
                quality = "Excellent"
            elif angular_error < 1.0 and omega_rel_error < 5.0:
                color = 'lightyellow'
                quality = "Good"
            else:
                color = 'lightcoral'
                quality = "Needs Improvement"
                
            metrics_text += f"\nQuality: {quality}"
            
        else:
            metrics_text = "No Hit - Ray missed geometry\n\n"
            metrics_text += "Cannot compare outputs for misses."
            color = 'lightgray'
        
        # Display metrics
        self.ax_comparison.text(
            0.1, 0.9, metrics_text,
            transform=self.ax_comparison.transAxes,
            verticalalignment='top',
            fontsize=9,
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.7)
        )
        
    def run(self):
        """Run the complete visualization pipeline."""
        print("\n" + "="*80)
        print("HegriVRU Interactive Visualization")
        print("="*80)
        
        # Step 1: Visualize scene
        print("\n[1/4] Visualizing scene...")
        self.visualize_scene()
        plt.pause(0.1)
        
        # Step 2: Discover manifold
        print("\n[2/4] Discovering manifold...")
        self.discover_and_visualize_manifold(num_sensors=4)
        plt.pause(0.1)
        
        # Step 3: Train hologram
        print("\n[3/4] Training neural hologram...")
        self.train_and_visualize(num_epochs=500)
        plt.pause(0.1)
        
        # Step 4: Compare outputs
        print("\n[4/4] Comparing oracle vs hologram...")
        # Test with a ray that will hit the circle
        test_point = np.array([0.0, 0.8])
        test_direction = np.array([0.0, 1.0])
        self.compare_outputs(test_point, test_direction)
        
        plt.tight_layout()
        print("\n✓ Visualization complete!")
        print("\nClose the window to exit.")
        plt.show()


if __name__ == "__main__":
    viz = HegriVRUVisualizer()
    viz.run()
