"""
Hologram Trainer (Distillery)
=============================

Orchestrates the creation and training of Neural Holograms.
- Generates training data via Oracle (wave simulation or ASM/Wigner).
- Manages the SIREN student model.
- Optimization loop.

NOTE: Oracles are ONLY used at training time. Rendering is done by Neural Holograms.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from typing import Tuple, Optional, List, Dict
import time

# Internal imports
from src.manifold_engine.core.data_structures import WavePacket3D, AABB
from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.alchemy.materials import MaterialProfile, MaterialLibrary
from src.alchemy.ingestion import ThreeMFImporter # Actual importer
from src.core.contracts import IPrimitiveAnchor # Base class for primitives
from src.training.wdf_data_generator import WDFDataGenerator, WDFTrainingConfig
from src.training.sampling import PhaseSpaceSampler, SamplingConfig

logger = logging.getLogger(__name__)

class HologramTrainer:
    """
    Manages the lifecycle of a Neural Hologram training session.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # State
        self.model: Optional[NeuralHologram3D] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[optim.lr_scheduler.LambdaLR] = None
        
        # Data
        self.train_inputs: Optional[torch.Tensor] = None # [N, 7]
        self.train_targets: Optional[torch.Tensor] = None # [N, 4]
        self.loss_history: List[float] = []
        
        # Configuration
        self.batch_size = 10000
        self.lr = 1e-4
        
        # Scene Object (The Teacher)
        self.teacher_object: Optional[IPrimitiveAnchor] = None 
        # Default AABB needs to be reasonable, but loaded mesh should override
        self.aabb = AABB(torch.tensor([-0.05,-0.05,-0.05], device=self.device), torch.tensor([0.05,0.05,0.05], device=self.device))
        self.material_preset: Optional[MaterialProfile] = None

    def initialize_model(self, hidden_dim=256, layers=5):
        """Reset and create a new student model."""
        self.model = NeuralHologram3D(hidden_dim=hidden_dim, num_layers=layers).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_history = []
        logger.info(f"Initialized SIREN model with {layers} layers, {hidden_dim} hidden units.")

    def load_mesh(self, file_path: str, material_name: str):
        """
        Load a 3MF mesh and assign material.
        Uses full alchemy ingestion pipeline.
        """
        logger.info(f"Loading mesh from {file_path} with material {material_name}")
        self.material_preset = MaterialLibrary.get_preset(material_name)
        
        # 1. Import Geometry
        importer = ThreeMFImporter(device=self.device)
        try:
            # Load primitive (likely a Composite or MaterialCompound)
            self.teacher_object = importer.load(file_path, decompose=True)
            
            # 2. Compute Bounds (AABB)
            if hasattr(self.teacher_object, 'get_spatial_bound'):
                self.aabb = self.teacher_object.get_spatial_bound()
                # Ensure bounds are on correct device
                self.aabb.min_corner = self.aabb.min_corner.to(self.device)
                self.aabb.max_corner = self.aabb.max_corner.to(self.device)
            else:
                logger.warning("Primitive does not expose get_spatial_bound, using default 10cm box.")
                self.aabb = AABB(
                    torch.tensor([-0.05,-0.05,-0.05], device=self.device), 
                    torch.tensor([0.05,0.05,0.05], device=self.device)
                )

            # Bounds info for UI
            min_c = self.aabb.min_corner.cpu().numpy()
            max_c = self.aabb.max_corner.cpu().numpy()
            dims = max_c - min_c
            
            return f"Loaded {file_path}\nMaterial: {material_name}\nBounds: {dims[0]:.3f}x{dims[1]:.3f}x{dims[2]:.3f}m"
            
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            # IMPORTANT: Reset teacher object if failed
            self.teacher_object = None
            return f"Error loading file: {e}"

    def generate_dataset(self, num_rays: int, mode: str = "Ray Oracle"):
        """
        Generate (Input, Label) pairs using the Teacher.
        """
        if mode == "Wave Oracle (WDF)":
            return self.generate_dataset_wdf(num_rays)

        if self.teacher_object is None:
            return "Error: No object loaded. Cannot generate data."
            
        logger.info(f"Generating {num_rays} rays using {mode}...")
        
        # Generate on front face (min Z face, firing +Z)
        # We assume object is centered or contained in AABB
        z_start = self.aabb.min_corner[2] - 0.01 # Start slightly outside
        w = self.aabb.max_corner[0] - self.aabb.min_corner[0]
        h = self.aabb.max_corner[1] - self.aabb.min_corner[1]
        
        # Safety check for zero-size bounds
        if w <= 0 or h <= 0:
            w = 0.1
            h = 0.1
        
        pos_x = self.aabb.min_corner[0] + torch.rand(num_rays, device=self.device) * w
        pos_y = self.aabb.min_corner[1] + torch.rand(num_rays, device=self.device) * h
        pos_z = torch.full((num_rays,), z_start, device=self.device)
        
        # Directions: Cone around +Z
        theta = (torch.rand(num_rays, device=self.device) * 2 - 1) * 0.5 # +/- 0.5 rad
        phi = torch.rand(num_rays, device=self.device) * 2 * np.pi
        
        sin_t = torch.sin(theta)
        dir_x = sin_t * torch.cos(phi)
        dir_y = sin_t * torch.sin(phi)
        dir_z = torch.cos(theta)
        
        dirs = torch.stack([dir_x, dir_y, dir_z], dim=1)
        dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
        
        lambdas = 0.4 + torch.rand(num_rays, 1, device=self.device) * 0.3
        
        # Construct WavePacket
        origins = torch.stack([pos_x, pos_y, pos_z], dim=1)
        
        packet = WavePacket3D(
            origins=origins,
            directions=dirs,
            spread_omega=torch.zeros(num_rays, 1, device=self.device),
            wavelengths=lambdas,
            optical_depth=torch.zeros(num_rays, 1, device=self.device),
            phase=torch.zeros(num_rays, 1, device=self.device),
            amplitude=torch.ones(num_rays, 1, device=self.device),
            coherence_mask=torch.ones(num_rays, 1, device=self.device),
            lumen_accum=torch.zeros(num_rays, 1, device=self.device),
            lumen_threshold=0.01,
            device=self.device
        )
        
        # --- Simulation ---
        try:
            lod_budget = torch.ones(num_rays, device=self.device)
            routing_in = self.teacher_object.query_manifold(packet, lod_budget)
            
            hit_mask = routing_in.hit_mask
            if not hit_mask.any():
                return "Warning: 0 rays hit the object. Check if camera is pointing at object."
                
            # Entry
            entry_pos = packet.origins + routing_in.geometric_depth * packet.directions
            entry_normal = routing_in.surface_normal
            
            # Refract In
            n1 = 1.0
            n2 = self.material_preset.ior_real(packet.wavelengths)
            
            def refract(d, n, eta):
                dot = torch.sum(d * n, dim=1, keepdim=True)
                n_eff = torch.where(dot < 0, n, -n)
                dot_eff = torch.sum(d * n_eff, dim=1, keepdim=True)
                c1 = -dot_eff
                cs2 = 1.0 - eta**2 * (1.0 - c1**2)
                tir_mask = cs2 < 0
                r_out = eta * d + (eta * c1 - torch.sqrt(torch.abs(cs2))) * n_eff
                return r_out, tir_mask

            eta_in = n1 / (n2 + 1e-6)
            dir_internal, tir_in = refract(packet.directions, entry_normal, eta_in)
            
            # Trace Inside
            inside_origins = entry_pos + 1e-4 * dir_internal
            inside_packet = WavePacket3D(
                origins=inside_origins,
                directions=dir_internal,
                spread_omega=packet.spread_omega,
                wavelengths=packet.wavelengths,
                optical_depth=packet.optical_depth,
                phase=packet.phase,
                amplitude=packet.amplitude,
                coherence_mask=packet.coherence_mask,
                lumen_accum=packet.lumen_accum,
                lumen_threshold=packet.lumen_threshold,
                device=self.device
            )
            
            routing_out = self.teacher_object.query_manifold(inside_packet, lod_budget)
            
            # Exit
            exit_normal = routing_out.surface_normal
            eta_out = n2 / 1.0
            dir_final, tir_out = refract(inside_packet.directions, exit_normal, eta_out)
            
            # Filtering
            # Ensure all masks are 1D [N] to avoid [N, N] broadcasting
            m1 = hit_mask.squeeze()
            m2 = routing_out.hit_mask.squeeze()
            m3 = (~tir_in).squeeze()
            m4 = (~tir_out).squeeze()
            
            valid_mask = m1 & m2 & m3 & m4
            
            if not valid_mask.any():
                return "Warning: Rays hit, but none exited successfully (TIR or trapped)."
            
            final_inputs = torch.cat([packet.origins, packet.directions, packet.wavelengths], dim=1)
            final_targets = torch.cat([dir_final, torch.ones(num_rays, 1, device=self.device)], dim=1)
            
            self.train_inputs = final_inputs[valid_mask].float()
            self.train_targets = final_targets[valid_mask].float()
            
            return f"Success: Generated {len(self.train_inputs)} valid samples."
            
        except Exception as e:
            logger.error(f"Simulation error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return f"Simulation Error: {e}"

    def generate_dataset_wdf(self, num_rays: int):
        """Generate training data via ASM propagation and WDF sampling."""
        if self.teacher_object is None:
            return "Error: No object loaded."
            
        logger.info(f"Generating {num_rays} rays using Wave Oracle (WDF)...")
        
        # 1. Rasterize to Field (Thin Element Approx)
        res = 256 # Resolution for wave sim
        
        # Compute bounds for grid
        min_c = self.aabb.min_corner
        max_c = self.aabb.max_corner
        center = (min_c + max_c) / 2
        # Use slightly larger FOV
        size = (max_c - min_c) * 1.5
        
        # Avoid zero size
        if size[0] <= 0: size[0] = 0.1
        if size[1] <= 0: size[1] = 0.1
        
        dx = size[0] / res
        dy = size[1] / res
        pixel_pitch = (dx + dy) / 2
        
        x = torch.linspace(center[0] - size[0]/2, center[0] + size[0]/2, res, device=self.device)
        y = torch.linspace(center[1] - size[1]/2, center[1] + size[1]/2, res, device=self.device)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
        
        # Rays origin: z_start
        z_start = min_c[2] - 0.01
        origins = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.full_like(grid_x.flatten(), z_start)], dim=1)
        directions = torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(origins.shape[0], -1)
        
        # Query Geometric Oracle
        N = len(origins)
        packet = WavePacket3D(
            origins=origins, directions=directions,
            spread_omega=torch.zeros(N, 1, device=self.device),
            wavelengths=torch.full((N, 1), 0.55, device=self.device), # 550nm
            optical_depth=torch.zeros(N, 1, device=self.device),
            phase=torch.zeros(N, 1, device=self.device),
            amplitude=torch.ones(N, 1, device=self.device),
            coherence_mask=torch.ones(N, 1, device=self.device),
            lumen_accum=torch.zeros(N, 1, device=self.device),
            lumen_threshold=0.01, device=self.device
        )
        
        lod_budget = torch.ones(N, device=self.device)
        routing = self.teacher_object.query_manifold(packet, lod_budget)
        
        # Convert to Complex Field (Thin Element)
        depth = routing.geometric_depth.squeeze()
        hit = routing.hit_mask.squeeze()
        
        wavelength = 0.55e-6
        k = 2 * np.pi / wavelength
        n_obj = 1.5
        dn = n_obj - 1.0
        
        phase_shift = k * dn * depth
        phase_field = torch.where(hit, phase_shift, torch.zeros_like(phase_shift))
        
        # Reshape to grid
        phase_grid = phase_field.view(res, res)
        # Simple amplitude: 1.0 everywhere (phase object)
        amplitude_grid = torch.ones(res, res, device=self.device) 
        
        # 2. WDF Generation
        config = WDFTrainingConfig(
            grid_size=(res, res),
            pixel_pitch=pixel_pitch.item(),
            wavelength=wavelength,
            propagation_distances=[0.1], # Sample at 10cm
            num_samples_per_distance=num_rays,
            device=self.device
        )
        generator = WDFDataGenerator(config)
        
        # Generate data
        data = generator.generate_from_phase_mask(
            phase_profile=phase_grid,
            amplitude=amplitude_grid,
            num_samples=num_rays
        )
        
        # 3. Store Data
        # Input: (p, d_in=[0,0,1], l)
        # Target: (d_out=WDF_dir)
        
        inputs = data['ray_origins']
        targets_dir = data['ray_directions']
        targets_omega = torch.zeros(inputs.shape[0], 1, device=self.device)
        
        self.train_inputs = torch.cat([
            inputs, 
            torch.tensor([[0,0,1]], device=self.device).expand(len(inputs), -1),
            data['wavelengths']
        ], dim=1).float()
        
        self.train_targets = torch.cat([
            targets_dir,
            targets_omega
        ], dim=1).float()
        
            return f"Success: Generated {len(self.train_inputs)} WDF samples (Phase-Space)."

    def generate_adaptive_dataset(self, config: SamplingConfig = None):
        """
        Generate training data using Adaptive Phase-Space Sampling ("Ticket Price").
        
        1. Pilot Pass: Coarse sampling of AABB faces + hemispheres.
        2. Simulation: Query Oracle.
        3. Analysis: Compute Jacobian (delta_omega) and variance.
        4. Refinement: Subdivide high-frequency regions.
        5. Simulation: Query Oracle for refined rays.
        6. Compilation: Merge all data into training set.
        """
        if self.teacher_object is None:
            return "Error: No teacher object loaded."
            
        config = config or SamplingConfig(device=self.device)
        sampler = PhaseSpaceSampler(self.teacher_object, config)
        
        logger.info("Phase 1: Pilot Sampling...")
        pilot_rays = sampler.generate_pilot_batch()
        
        # Helper to simulate rays through the object
        def simulate(rays: WavePacket3D):
            N = rays.origins.shape[0]
            lod = torch.ones(N, device=self.device)
            
            # 1. Intersection & Routing
            routing = self.teacher_object.query_manifold(rays, lod)
            
            # 2. Filter hits
            # We only learn from rays that interact (or pass through if we model transparent volume)
            # But here we want the IO mapping.
            # If a ray misses, the mapping is Identity (d_out = d_in).
            # We should include misses if we want the hologram to handle the AABB fully!
            # Yes, AABB "Event Horizon" means we must handle everything entering it.
            
            # However, for efficiency, we often skip misses in training if the runtime checks AABB intersection first.
            # But the primitive *is* the AABB wrapper.
            # If we want correct gradients at silhouette, we need misses too?
            # Or we rely on AABB intersection check at runtime.
            # Let's stick to HITS for now to focus capacity on the object.
            
            # For Emitter/Reflector training, the logic is specific.
            # This method is generic "Routing" training (Input Ray -> Output Ray).
            # It maps to NeuralHologram3D.
            
            # Note: Current trainer assumes NeuralHologram3D (Routing).
            # Future Emitter/Reflector trainers will be different classes or methods.
            
            return routing

        logger.info(f"  Simulating {len(pilot_rays)} pilot rays...")
        pilot_routing = simulate(pilot_rays)
        
        # Analyze
        if config.use_adaptive:
            logger.info("Phase 2: Adaptive Analysis...")
            metrics = sampler.analyze_batch(pilot_rays, pilot_routing)
            refine_mask = metrics['refine_mask']
            
            n_refine = refine_mask.sum().item()
            logger.info(f"  Identified {n_refine} rays for refinement ({100*n_refine/len(pilot_rays):.1f}%)")
            
            if n_refine > 0:
                logger.info("Phase 3: Refinement...")
                refined_rays = sampler.subdivide_and_resample(pilot_rays, refine_mask)
                
                logger.info(f"  Simulating {len(refined_rays)} refined rays...")
                refined_routing = simulate(refined_rays)
                
                # Merge results
                # We keep pilot rays (coarse coverage) AND refined rays (detail)
                # Alternatively, discard parents of refined rays? 
                # Keeping both is fine, essentially importance sampling.
                
                # Concatenate Inputs
                final_origins = torch.cat([pilot_rays.origins, refined_rays.origins], dim=0)
                final_directions = torch.cat([pilot_rays.directions, refined_rays.directions], dim=0)
                final_wavelengths = torch.cat([pilot_rays.wavelengths, refined_rays.wavelengths], dim=0)
                
                # Concatenate Outputs
                final_next_dir = torch.cat([pilot_routing.next_direction, refined_routing.next_direction], dim=0)
                final_delta_omega = torch.cat([pilot_routing.delta_omega, refined_routing.delta_omega], dim=0)
                final_hit = torch.cat([pilot_routing.hit_mask, refined_routing.hit_mask], dim=0)
            else:
                # No refinement needed
                final_origins = pilot_rays.origins
                final_directions = pilot_rays.directions
                final_wavelengths = pilot_rays.wavelengths
                final_next_dir = pilot_routing.next_direction
                final_delta_omega = pilot_routing.delta_omega
                final_hit = pilot_routing.hit_mask
        else:
            # No adaptive
            final_origins = pilot_rays.origins
            final_directions = pilot_rays.directions
            final_wavelengths = pilot_rays.wavelengths
            final_next_dir = pilot_routing.next_direction
            final_delta_omega = pilot_routing.delta_omega
            final_hit = pilot_routing.hit_mask
            
        # Filter to Hits
        hit_mask = final_hit.squeeze()
        if not hit_mask.any():
            return "Warning: No rays hit the object."
            
        valid_origins = final_origins[hit_mask]
        valid_dirs = final_directions[hit_mask]
        valid_waves = final_wavelengths[hit_mask]
        valid_next_dir = final_next_dir[hit_mask]
        valid_omega = final_delta_omega[hit_mask]
        
        # Format for training
        # Input: (x, y, z, dx, dy, dz, lambda)
        self.train_inputs = torch.cat([
            valid_origins,
            valid_dirs,
            valid_waves
        ], dim=1).float()
        
        # Target: (out_dx, out_dy, out_dz, delta_omega)
        self.train_targets = torch.cat([
            valid_next_dir,
            valid_omega
        ], dim=1).float()
        
        return f"Success: Generated {len(self.train_inputs)} adaptive samples."

    def debug_trace_ray(self, x, y, angle_x, angle_y):
        """
        Trace a single ray through the Oracle and return the full path.
        Used for diagnostics.
        Returns: List of points [Start, Entry, Exit, End]
        """
        if self.teacher_object is None or self.material_preset is None:
            return None, "Oracle not ready"

        # Setup Ray
        # ... (existing logic)
        z_start = self.aabb.min_corner[2] - 0.05 # Start well outside
        pos = torch.tensor([[x, y, z_start]], device=self.device)
        
        ax = np.radians(angle_x)
        ay = np.radians(angle_y)
        dz = np.sqrt(1 - np.sin(ax)**2 - np.sin(ay)**2)
        d = torch.tensor([[np.sin(ax), np.sin(ay), dz]], device=self.device)
        l = torch.tensor([[0.55]], device=self.device) # Green 550nm
        
        packet = WavePacket3D(
            origins=pos, directions=d, spread_omega=torch.zeros(1, 1, device=self.device),
            wavelengths=l, optical_depth=torch.zeros(1, 1, device=self.device),
            phase=torch.zeros(1, 1, device=self.device), amplitude=torch.ones(1, 1, device=self.device),
            coherence_mask=torch.ones(1, 1, device=self.device), lumen_accum=torch.zeros(1, 1, device=self.device),
            lumen_threshold=0.01, device=self.device
        )
        
        path_points = [pos.cpu().numpy()[0]]
        status = "Ray Launched"
        
        try:
            # 1. Hit Entry
            routing_in = self.teacher_object.query_manifold(packet, torch.ones(1, device=self.device))
            
            if not routing_in.hit_mask.item():
                end_pos = pos + d * 0.5 # Missed, draw long ray
                path_points.append(end_pos.cpu().numpy()[0])
                return path_points, "Missed Object"
                
            entry_pos = packet.origins + routing_in.geometric_depth * packet.directions
            path_points.append(entry_pos.cpu().numpy()[0])
            
            # Refract In
            n1 = 1.0
            n2 = self.material_preset.ior_real(l)
            eta_in = n1 / n2
            
            def refract(d, n, eta):
                dot = torch.sum(d * n, dim=1, keepdim=True)
                n_eff = torch.where(dot < 0, n, -n)
                dot_eff = torch.sum(d * n_eff, dim=1, keepdim=True)
                c1 = -dot_eff
                cs2 = 1.0 - eta**2 * (1.0 - c1**2)
                if cs2.item() < 0: return None, True # TIR
                r_out = eta * d + (eta * c1 - torch.sqrt(cs2)) * n_eff
                return r_out, False

            dir_internal, tir_in = refract(d, routing_in.surface_normal, eta_in)
            if tir_in:
                return path_points, "Reflected at Surface (TIR condition?)"
            
            # Trace Internal
            inside_pos = entry_pos + 1e-4 * dir_internal
            inside_packet = WavePacket3D(
                origins=inside_pos, directions=dir_internal, spread_omega=packet.spread_omega,
                wavelengths=l, optical_depth=packet.optical_depth, phase=packet.phase,
                amplitude=packet.amplitude, coherence_mask=packet.coherence_mask,
                lumen_accum=packet.lumen_accum, lumen_threshold=packet.lumen_threshold, device=self.device
            )
            
            routing_out = self.teacher_object.query_manifold(inside_packet, torch.ones(1, device=self.device))
            
            if not routing_out.hit_mask.item():
                # Trapped? Or geometry error?
                end_pos = inside_pos + dir_internal * 0.1
                path_points.append(end_pos.cpu().numpy()[0])
                return path_points, "Lost Inside Object"
                
            exit_pos = inside_packet.origins + routing_out.geometric_depth * inside_packet.directions
            path_points.append(exit_pos.cpu().numpy()[0])
            
            # Refract Out
            eta_out = n2 / 1.0
            dir_final, tir_out = refract(dir_internal, routing_out.surface_normal, eta_out)
            
            if tir_out:
                # TIR at exit -> Internal Reflection
                # For visualizer, we just stop here or show bounce
                return path_points, "Trapped by TIR at Exit"
                
            # Final Ray
            final_end = exit_pos + dir_final * 0.2
            path_points.append(final_end.cpu().numpy()[0])
            
            return path_points, "Success: Ray Exited"
            
        except Exception as e:
            return path_points, f"Error: {str(e)}"

    def render_oracle_view(self, res_x=256, res_y=256):
        """
        Render a sensor view (Hit Mask/Depth) of the Teacher Object.
        Returns: Numpy array [H, W] (Depth)
        """
        if self.teacher_object is None:
            return None, "No Object"
            
        # 1. Create Ray Grid
        # Use 10% larger bounds to see edges
        min_c = self.aabb.min_corner
        max_c = self.aabb.max_corner
        center = (min_c + max_c) / 2
        size = (max_c - min_c) * 1.2
        
        x = torch.linspace(center[0] - size[0]/2, center[0] + size[0]/2, res_x, device=self.device)
        y = torch.linspace(center[1] - size[1]/2, center[1] + size[1]/2, res_y, device=self.device)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
        
        # Rays origin: [grid_x, grid_y, min_z - margin]
        z_start = min_c[2] - 0.1
        origins = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.full_like(grid_x.flatten(), z_start)], dim=1)
        
        # Directions: +Z
        directions = torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(origins.shape[0], -1)
        
        # 2. WavePacket
        N = len(origins)
        # Batch processing if N is too large? 500x500 = 250k is fine.
        
        packet = WavePacket3D(
            origins=origins, directions=directions,
            spread_omega=torch.zeros(N, 1, device=self.device),
            wavelengths=torch.full((N, 1), 0.55, device=self.device),
            optical_depth=torch.zeros(N, 1, device=self.device),
            phase=torch.zeros(N, 1, device=self.device),
            amplitude=torch.ones(N, 1, device=self.device),
            coherence_mask=torch.ones(N, 1, device=self.device),
            lumen_accum=torch.zeros(N, 1, device=self.device),
            lumen_threshold=0.01, device=self.device
        )
        
        try:
            # 3. Query
            lod_budget = torch.ones(N, device=self.device)
            routing = self.teacher_object.query_manifold(packet, lod_budget)
            
            # 4. Reshape to Image
            depth = routing.geometric_depth.squeeze() # [N]
            hit = routing.hit_mask.squeeze() # [N]
            
            # Filter hits
            # Use NaN for background
            depth_viz = torch.where(hit, depth, torch.tensor(float('nan'), device=self.device))
            
            img = depth_viz.view(res_y, res_x).cpu().numpy()
            return img, "Success"
        except Exception as e:
            logger.error(f"Render error: {e}")
            return None, f"Render Error: {e}"

    def train_epoch(self) -> float:
        """Run one epoch of training. Returns average loss."""
        if self.train_inputs is None or len(self.train_inputs) == 0:
            return 0.0
            
        self.model.train()
        total_loss = 0
        steps = 0
        
        N = self.train_inputs.shape[0]
        perm = torch.randperm(N)
        
        for i in range(0, N, self.batch_size):
            idx = perm[i : i + self.batch_size]
            batch_in = self.train_inputs[idx]
            batch_tgt = self.train_targets[idx]
            
            if len(batch_in) == 0: continue
            
            target_dir = batch_tgt[:, :3]
            target_omega = batch_tgt[:, 3:]
            
            p = batch_in[:, :3]
            d = batch_in[:, 3:6]
            l = batch_in[:, 6:7]
            
            pred_dir, pred_omega = self.model(p, d, l)
            
            dot = torch.sum(pred_dir * target_dir, dim=1, keepdim=True)
            loss_dir = torch.mean(1.0 - dot)
            loss_omega = nn.functional.mse_loss(pred_omega, target_omega)
            
            loss = loss_dir + 0.1 * loss_omega
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            steps += 1
            
        avg_loss = total_loss / steps if steps > 0 else 0.0
        self.loss_history.append(avg_loss)
        return avg_loss

    def save_model(self, path: str):
        if self.model:
            torch.save(self.model.state_dict(), path)
            return f"Saved to {path}"
        return "No model to save."

    def test_inference(self, x, y, angle_x, angle_y):
        if self.model is None: return None
        self.model.eval()
        with torch.no_grad():
            # Use bounds min Z for input plane
            z_in = self.aabb.min_corner[2]
            pos = torch.tensor([[x, y, z_in]], device=self.device)
            
            ax = np.radians(angle_x)
            ay = np.radians(angle_y)
            dz = np.sqrt(1 - np.sin(ax)**2 - np.sin(ay)**2)
            d = torch.tensor([[np.sin(ax), np.sin(ay), dz]], device=self.device)
            l = torch.tensor([[0.55]], device=self.device)
            
            pred_dir, pred_omega = self.model(pos, d, l)
            
            return {
                "in_pos": pos.cpu().numpy(),
                "in_dir": d.cpu().numpy(),
                "out_pos": pos.cpu().numpy(),
                "out_dir": pred_dir.cpu().numpy()
            }
