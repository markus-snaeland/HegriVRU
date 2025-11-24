"""
Enhanced HegriVRU Visualization with Multiple Primitives

Shows the complete optical path tracing process:
1. Multiple primitives (circle, prism, back box)
2. High-density ray sampling showing ALL rays (contributing and non-contributing)
3. Color-coded visualization:
   - Green: Rays that contribute to manifold (hit sensors)
   - Red: Rays that miss (don't contribute)
   - Blue: Oracle ground truth
   - Orange: Neural hologram prediction
4. Interactive controls to adjust ray density and sensor positions
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch
from matplotlib.widgets import Button, Slider
from matplotlib.collections import LineCollection
from typing import Dict, Tuple, List, Optional

from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.discovery.manifold_2d import discover_manifold_backward
from HegriVRU.training.oracle_training import train_neural_hologram
from HegriVRU.core.contracts import OracleQuery


class EnhancedVisualizer:
    """Enhanced visualization showing the complete ray tracing process."""
    
    def __init__(self):
        # Create figure with enhanced layout
        self.fig = plt.figure(figsize=(20, 12))
        self.fig.suptitle('HegriVRU: Complete Ray Tracing Analysis', 
                         fontsize=18, fontweight='bold')
        
        # Create grid layout
        gs = self.fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main visualization (large, left side)
        self.ax_main = self.fig.add_subplot(gs[:2, :2])
        
        # Ray statistics
        self.ax_stats = self.fig.add_subplot(gs[0, 2])
        
        # Manifold points
        self.ax_manifold = self.fig.add_subplot(gs[1, 2])
        
        # Training progress
        self.ax_training = self.fig.add_subplot(gs[2, 0])
        
        # Oracle vs Hologram comparison
        self.ax_oracle = self.fig.add_subplot(gs[2, 1])
        self.ax_hologram = self.fig.add_subplot(gs[2, 2])
        
        # Create primitives
        self.primitives = []
        self.oracles = []
        self.create_scene()
        
        # State
        self.manifold = None
        self.hologram = None
        self.training_metrics = None
        self.all_rays = None  # Store all ray paths for visualization
        
    def create_scene(self):
        """Create a complex scene with multiple primitives."""
        print("🎨 Creating multi-primitive scene...")
        
        # 1. Circle (lens element)
        circle = AnalyticCircle2D(
            center=[0.0, 2.5],
            radius=0.8,
            ior=1.5
        )
        self.primitives.append(('circle', circle))
        self.oracles.append(AnalyticSnellOracle2D(circle))
        
        # 2. Back box (black absorber/detector)
        # Simulated as a circle for now (would need box primitive)
        back_box = AnalyticCircle2D(
            center=[0.0, 5.0],
            radius=1.5,
            ior=1.0  # No refraction, just absorption
        )
        self.primitives.append(('back_box', back_box))
        
        # 3. Prism (simulated as another circle at different position)
        # In full implementation, would be a triangle/polygon primitive
        prism = AnalyticCircle2D(
            center=[2.0, 1.5],
            radius=0.6,
            ior=1.7
        )
        self.primitives.append(('prism', prism))
        self.oracles.append(AnalyticSnellOracle2D(prism))
        
        print(f"✓ Created {len(self.primitives)} primitives")
        
    def trace_dense_rays(self, num_rays=500):
        """Trace a high density of rays to show contributing vs non-contributing."""
        print(f"\n🔬 Tracing {num_rays} rays with full path analysis...")
        
        # Create a dense grid of ray origins and directions
        ray_data = {
            'origins': [],
            'directions': [],
            'paths': [],
            'contributes': [],
            'hit_primitive': [],
            'importance': []
        }
        
        # Generate rays from bottom of scene, pointing upward in a fan pattern
        y_start = 0.0
        x_positions = np.linspace(-3, 3, num_rays // 10)
        angles = np.linspace(-60, 60, 10)  # degrees
        
        for x in x_positions:
            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                origin = np.array([x, y_start])
                direction = np.array([np.sin(angle_rad), np.cos(angle_rad)])
                
                # Trace this ray through the scene
                path, contributes, hit_prim, importance = self.trace_single_ray(
                    origin, direction
                )
                
                ray_data['origins'].append(origin)
                ray_data['directions'].append(direction)
                ray_data['paths'].append(path)
                ray_data['contributes'].append(contributes)
                ray_data['hit_primitive'].append(hit_prim)
                ray_data['importance'].append(importance)
        
        self.all_rays = ray_data
        num_contributing = sum(ray_data['contributes'])
        print(f"✓ {num_contributing}/{len(ray_data['contributes'])} rays contribute to manifold")
        print(f"  Sparsity: {num_contributing/len(ray_data['contributes']):.3f}")
        
        return ray_data
    
    def trace_single_ray(self, origin, direction, max_bounces=5):
        """
        Trace a single ray through the scene.
        
        Returns:
            path: List of (start, end) segments
            contributes: Boolean - does this ray reach a sensor?
            hit_primitive: Which primitive was hit (if any)
            importance: Importance weight from beam divergence
        """
        path = []
        current_pos = origin.copy()
        current_dir = direction.copy()
        contributes = False
        hit_primitive = None
        importance = 0.0
        
        for bounce in range(max_bounces):
            # Find nearest intersection with any primitive
            nearest_t = float('inf')
            nearest_prim_idx = -1
            
            for idx, (prim_type, prim) in enumerate(self.primitives):
                if prim_type == 'back_box':
                    continue  # Skip back box in ray tracing for now
                    
                # Ray-circle intersection
                center = prim.center.cpu().numpy()
                radius = prim.radius.cpu().numpy()
                
                # Solve: ||origin + t*dir - center||^2 = radius^2
                oc = current_pos - center
                a = np.dot(current_dir, current_dir)
                b = 2.0 * np.dot(oc, current_dir)
                c = np.dot(oc, oc) - radius**2
                
                discriminant = b**2 - 4*a*c
                if discriminant >= 0:
                    t1 = (-b - np.sqrt(discriminant)) / (2*a)
                    t2 = (-b + np.sqrt(discriminant)) / (2*a)
                    
                    # Take first positive intersection
                    t = t1 if t1 > 0.001 else (t2 if t2 > 0.001 else -1)
                    
                    if t > 0 and t < nearest_t:
                        nearest_t = t
                        nearest_prim_idx = idx
            
            if nearest_prim_idx < 0:
                # No intersection - ray continues to infinity
                end_pos = current_pos + 10 * current_dir
                path.append((current_pos.copy(), end_pos))
                break
            
            # Ray hit a primitive
            hit_pos = current_pos + nearest_t * current_dir
            path.append((current_pos.copy(), hit_pos.copy()))
            
            if hit_primitive is None:
                hit_primitive = nearest_prim_idx
            
            # Query oracle for refraction
            prim_type, prim = self.primitives[nearest_prim_idx]
            if nearest_prim_idx < len(self.oracles):
                oracle = self.oracles[nearest_prim_idx]
                
                query = OracleQuery(
                    positions=torch.tensor([hit_pos], dtype=torch.float32),
                    directions=torch.tensor([current_dir], dtype=torch.float32),
                    wavelengths=torch.tensor([[0.5]], dtype=torch.float32)
                )
                
                response = oracle.query_routing(query)
                
                if response.hit_mask[0].item():
                    # Refract
                    current_dir = response.next_direction[0].cpu().numpy()
                    current_pos = hit_pos + 0.001 * current_dir  # Offset slightly
                    importance = response.delta_omega[0].item()
                else:
                    # No valid refraction (total internal reflection or miss)
                    break
            else:
                break
        
        # Check if ray reaches sensor region (y > 4.5 in central region)
        if len(path) > 0:
            final_pos = path[-1][1]
            if final_pos[1] > 4.5 and abs(final_pos[0]) < 2.0:
                contributes = True
        
        return path, contributes, hit_primitive, importance
    
    def visualize_main_scene(self):
        """Visualize the complete scene with all rays."""
        self.ax_main.clear()
        self.ax_main.set_title('Complete Ray Tracing: Contributing (Green) vs Non-Contributing (Red)', 
                               fontweight='bold', fontsize=14)
        self.ax_main.set_xlabel('X Position (μm)', fontsize=12)
        self.ax_main.set_ylabel('Y Position (μm)', fontsize=12)
        self.ax_main.set_aspect('equal')
        self.ax_main.grid(True, alpha=0.2)
        
        # Draw primitives
        for prim_type, prim in self.primitives:
            center = prim.center.cpu().numpy()
            radius = prim.radius.cpu().numpy()
            
            if prim_type == 'circle':
                patch = Circle(center, radius, fill=True, color='lightblue', 
                              alpha=0.4, edgecolor='blue', linewidth=2, 
                              label='Lens (IOR=1.5)')
            elif prim_type == 'prism':
                patch = Circle(center, radius, fill=True, color='lightcoral',
                              alpha=0.4, edgecolor='red', linewidth=2,
                              label='Prism (IOR=1.7)')
            elif prim_type == 'back_box':
                # Draw as rectangle
                width = radius * 2
                height = radius * 1.5
                patch = Rectangle((center[0] - width/2, center[1] - height/2),
                                 width, height, fill=True, color='black',
                                 alpha=0.7, edgecolor='white', linewidth=2,
                                 label='Back Box (Detector)')
            
            self.ax_main.add_patch(patch)
        
        # Draw sensor region
        sensor_region = Rectangle((-2, 4.5), 4, 0.5, fill=True, color='yellow',
                                 alpha=0.2, edgecolor='orange', linewidth=2,
                                 linestyle='--', label='Sensor Region')
        self.ax_main.add_patch(sensor_region)
        
        # Draw all rays
        if self.all_rays is not None:
            for i, (path, contributes) in enumerate(zip(self.all_rays['paths'], 
                                                         self.all_rays['contributes'])):
                color = 'green' if contributes else 'red'
                alpha = 0.6 if contributes else 0.15
                linewidth = 1.5 if contributes else 0.5
                
                for segment in path:
                    start, end = segment
                    self.ax_main.plot([start[0], end[0]], [start[1], end[1]],
                                     color=color, alpha=alpha, linewidth=linewidth)
        
        self.ax_main.set_xlim(-4, 4)
        self.ax_main.set_ylim(-0.5, 6)
        self.ax_main.legend(loc='upper right', fontsize=10)
        
    def visualize_ray_statistics(self):
        """Show statistics about ray contributions."""
        self.ax_stats.clear()
        self.ax_stats.set_title('Ray Statistics', fontweight='bold')
        self.ax_stats.axis('off')
        
        if self.all_rays is None:
            return
        
        total_rays = len(self.all_rays['contributes'])
        contributing = sum(self.all_rays['contributes'])
        non_contributing = total_rays - contributing
        
        # Hit statistics by primitive
        hit_counts = {}
        for hit_prim in self.all_rays['hit_primitive']:
            if hit_prim is not None and hit_prim >= 0:
                prim_name = self.primitives[hit_prim][0]
                hit_counts[prim_name] = hit_counts.get(prim_name, 0) + 1
        
        stats_text = "RAY ANALYSIS\n" + "="*35 + "\n\n"
        stats_text += f"Total Rays Traced:    {total_rays}\n"
        stats_text += f"Contributing (🟢):    {contributing} ({contributing/total_rays*100:.1f}%)\n"
        stats_text += f"Non-Contributing (🔴): {non_contributing} ({non_contributing/total_rays*100:.1f}%)\n\n"
        
        stats_text += "SPARSITY INSIGHT:\n"
        stats_text += f"  Only {contributing/total_rays*100:.1f}% of rays reach sensors!\n"
        stats_text += f"  {non_contributing/total_rays*100:.1f}% are 'wasted' computation\n\n"
        
        stats_text += "HITS BY PRIMITIVE:\n"
        for prim_name, count in hit_counts.items():
            stats_text += f"  {prim_name}: {count}\n"
        
        stats_text += "\n" + "="*35 + "\n"
        stats_text += "This is why manifold\n"
        stats_text += "discovery is crucial:\n"
        stats_text += "Focus only on rays\n"
        stats_text += "that contribute!"
        
        self.ax_stats.text(0.05, 0.95, stats_text,
                          transform=self.ax_stats.transAxes,
                          verticalalignment='top',
                          fontsize=9,
                          fontfamily='monospace',
                          bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    def visualize_manifold_points(self):
        """Visualize discovered manifold points."""
        self.ax_manifold.clear()
        self.ax_manifold.set_title('Manifold M^ε\n(Sparse Contributing Points)', 
                                   fontweight='bold', fontsize=10)
        self.ax_manifold.set_xlabel('X (μm)', fontsize=9)
        self.ax_manifold.set_ylabel('Y (μm)', fontsize=9)
        self.ax_manifold.set_aspect('equal')
        self.ax_manifold.grid(True, alpha=0.2)
        
        # Draw primitives (outline only)
        for prim_type, prim in self.primitives:
            center = prim.center.cpu().numpy()
            radius = prim.radius.cpu().numpy()
            
            if prim_type != 'back_box':
                circle = Circle(center, radius, fill=False, edgecolor='gray',
                               linewidth=1, linestyle='--', alpha=0.3)
                self.ax_manifold.add_patch(circle)
        
        if self.manifold is not None:
            positions = self.manifold['positions'].cpu().numpy()
            importance = self.manifold['importance'].cpu().numpy().flatten()
            
            scatter = self.ax_manifold.scatter(
                positions[:, 0], positions[:, 1],
                c=importance, s=15, cmap='plasma', alpha=0.7
            )
            
            cbar = plt.colorbar(scatter, ax=self.ax_manifold)
            cbar.set_label('δΩ', rotation=0, labelpad=15, fontsize=9)
            
            # Add text
            M = len(positions)
            sparsity = self.manifold['sparsity']
            text = f"Points: {M}\nSparsity: {sparsity:.3f}"
            self.ax_manifold.text(0.02, 0.98, text,
                                 transform=self.ax_manifold.transAxes,
                                 verticalalignment='top',
                                 fontsize=9,
                                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        self.ax_manifold.set_xlim(-4, 4)
        self.ax_manifold.set_ylim(-0.5, 6)
    
    def discover_manifold_from_sensors(self):
        """Discover manifold using backward cone tracing."""
        print("\n🔍 Discovering manifold from sensor positions...")
        
        # Define sensors at the sensor region
        sensor_positions = torch.tensor([
            [-1.5, 4.5],
            [-0.5, 4.5],
            [0.5, 4.5],
            [1.5, 4.5],
        ])
        
        sensor_directions = torch.tensor([
            [0.3, -1.0],
            [0.1, -1.0],
            [-0.1, -1.0],
            [-0.3, -1.0],
        ])
        sensor_directions = sensor_directions / sensor_directions.norm(dim=1, keepdim=True)
        
        # Use first oracle (circle) for manifold discovery
        self.manifold = discover_manifold_backward(
            oracle=self.oracles[0],
            sensor_positions=sensor_positions,
            sensor_directions=sensor_directions,
            wavelength=0.5,
            epsilon=0.001,
            max_distance=6.0,
            num_samples=200,
            cone_angle=0.2,
            num_rays_per_cone=20
        )
        
        M = self.manifold['positions'].shape[0]
        print(f"✓ Manifold discovered: {M} points, sparsity={self.manifold['sparsity']:.3f}")
    
    def train_hologram(self):
        """Train neural hologram on manifold."""
        print("\n🧠 Training neural hologram...")
        
        self.hologram, self.training_metrics = train_neural_hologram(
            manifold=self.manifold,
            oracle=self.oracles[0],
            num_epochs=300,
            learning_rate=1e-4,
            batch_size=128,
            hidden_dim=256,
            num_layers=5,
            target_psnr=50.0,
            verbose=False
        )
        
        print(f"✓ Training complete: {self.training_metrics['best_psnr']:.2f} dB")
        
        # Visualize training
        self.ax_training.clear()
        self.ax_training.set_title('Neural Hologram Training', fontweight='bold', fontsize=10)
        self.ax_training.set_xlabel('Epoch', fontsize=9)
        self.ax_training.set_ylabel('PSNR (dB)', fontsize=9)
        
        epochs = range(len(self.training_metrics['test_psnr']))
        self.ax_training.plot(epochs, self.training_metrics['test_psnr'], 
                             'g-', linewidth=2, label='Test PSNR')
        self.ax_training.axhline(y=50, color='r', linestyle='--', 
                                linewidth=1, label='Retirement (50dB)')
        self.ax_training.grid(True, alpha=0.3)
        self.ax_training.legend(fontsize=8)
        
        best_text = f"Best: {self.training_metrics['best_psnr']:.2f} dB\n@ epoch {self.training_metrics['best_epoch']}"
        self.ax_training.text(0.98, 0.02, best_text,
                             transform=self.ax_training.transAxes,
                             horizontalalignment='right',
                             verticalalignment='bottom',
                             fontsize=9,
                             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    def compare_oracle_hologram(self):
        """Compare oracle and hologram on sample queries."""
        if self.hologram is None or self.manifold is None:
            return
        
        # Pick a few sample points from manifold
        num_samples = min(5, self.manifold['positions'].shape[0])
        indices = torch.randperm(self.manifold['positions'].shape[0])[:num_samples]
        
        test_pos = self.manifold['positions'][indices]
        test_dir = self.manifold['directions'][indices]
        test_wl = self.manifold['wavelengths'][indices]
        
        # Oracle query
        query = OracleQuery(positions=test_pos, directions=test_dir, wavelengths=test_wl)
        oracle_resp = self.oracles[0].query_routing(query)
        
        # Hologram query
        self.hologram.eval()
        with torch.no_grad():
            holo_dir, holo_omega = self.hologram(test_pos, test_dir, test_wl)
        
        # Visualize oracle
        self.visualize_predictions(self.ax_oracle, 'Oracle (Ground Truth)', 
                                   test_pos, test_dir, oracle_resp.next_direction,
                                   oracle_resp.hit_mask, 'blue')
        
        # Visualize hologram
        self.visualize_predictions(self.ax_hologram, 'Neural Hologram (H_θ)',
                                   test_pos, test_dir, holo_dir,
                                   oracle_resp.hit_mask, 'orange')
    
    def visualize_predictions(self, ax, title, positions, in_dirs, out_dirs, hit_mask, color):
        """Visualize query predictions."""
        ax.clear()
        ax.set_title(title, fontweight='bold', fontsize=10)
        ax.set_xlabel('X (μm)', fontsize=9)
        ax.set_ylabel('Y (μm)', fontsize=9)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        
        # Draw circle
        circle = self.primitives[0][1]
        center = circle.center.cpu().numpy()
        radius = circle.radius.cpu().numpy()
        patch = Circle(center, radius, fill=True, color='lightblue',
                      alpha=0.3, edgecolor='blue', linewidth=1)
        ax.add_patch(patch)
        
        # Draw predictions
        positions = positions.cpu().numpy()
        in_dirs = in_dirs.cpu().numpy()
        out_dirs = out_dirs.cpu().numpy()
        hit_mask = hit_mask.cpu().numpy()
        
        for i in range(len(positions)):
            if hit_mask[i]:
                pos = positions[i]
                in_dir = in_dirs[i]
                out_dir = out_dirs[i]
                
                # Draw incident ray (short)
                start = pos - 0.3 * in_dir
                ax.arrow(start[0], start[1], 0.3*in_dir[0], 0.3*in_dir[1],
                        head_width=0.05, head_length=0.05, fc='gray', ec='gray', alpha=0.5)
                
                # Draw refracted ray
                ax.arrow(pos[0], pos[1], out_dir[0], out_dir[1],
                        head_width=0.08, head_length=0.08, fc=color, ec=color, alpha=0.7)
                
                ax.plot(pos[0], pos[1], 'ko', markersize=3)
        
        ax.set_xlim(-3, 3)
        ax.set_ylim(0.5, 4.5)
    
    def run(self):
        """Run the complete enhanced visualization."""
        print("\n" + "="*80)
        print("Enhanced HegriVRU Visualization: Complete Ray Analysis")
        print("="*80)
        
        # Step 1: Dense ray tracing
        print("\n[1/5] Tracing dense ray field...")
        self.trace_dense_rays(num_rays=500)
        
        # Step 2: Visualize scene and rays
        print("\n[2/5] Visualizing scene with all rays...")
        self.visualize_main_scene()
        self.visualize_ray_statistics()
        
        # Step 3: Discover manifold
        print("\n[3/5] Discovering sparse manifold...")
        self.discover_manifold_from_sensors()
        self.visualize_manifold_points()
        
        # Step 4: Train hologram
        print("\n[4/5] Training neural hologram...")
        self.train_hologram()
        
        # Step 5: Compare oracle and hologram
        print("\n[5/5] Comparing oracle vs hologram...")
        self.compare_oracle_hologram()
        
        plt.tight_layout()
        print("\n✓ Enhanced visualization complete!")
        print("\nKey Insights:")
        print("  • GREEN rays: Contribute to manifold (reach sensors)")
        print("  • RED rays: Don't contribute (wasted computation)")
        print("  • This shows WHY manifold discovery is crucial!")
        print("\nClose window to exit.")
        plt.show()


if __name__ == "__main__":
    viz = EnhancedVisualizer()
    viz.run()
