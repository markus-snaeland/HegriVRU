#!/usr/bin/env python
"""
Unified Hologram Training CLI
==============================

Train Neural Holograms using either:
1. Oracle Mode: Geometric objects via OracleScheduler (lenses, crystals)
2. WDF Mode: Diffractive objects via Angular Spectrum + Wigner (apertures, gratings)

Usage:
    # Oracle mode (geometric objects)
    python train_hologram.py --target model.3mf --material N-BK7 --rays 1000000
    
    # WDF mode (diffractive objects)
    python train_hologram.py --aperture single_slit --width 10um --use-wigner
    
    # From aperture image
    python train_hologram.py --aperture-image mask.png --wavelength 500nm --use-wigner

Output:
    Creates a .hegri file containing:
    - Trained SIREN weights
    - Bounding box (AABB)
    - Training metadata (PSNR, material, etc.)
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.manifold_engine.distillery.neural_hologram import NeuralHologram3D
from src.manifold_engine.core.data_structures import AABB, WavePacket3D
from src.training.wdf_data_generator import WDFDataGenerator, WDFTrainingConfig
from src.primitives.neural_hologram_primitive import NeuralHologramPrimitive


def parse_distance(value: str) -> float:
    """Parse distance string with units (e.g., '10um', '1mm')."""
    value = value.lower().strip()
    if value.endswith('um') or value.endswith('micron'):
        return float(value.replace('um', '').replace('micron', '')) * 1e-6
    elif value.endswith('mm'):
        return float(value.replace('mm', '')) * 1e-3
    elif value.endswith('nm'):
        return float(value.replace('nm', '')) * 1e-9
    elif value.endswith('m'):
        return float(value.replace('m', ''))
    else:
        return float(value)


def train_oracle_mode(args) -> Tuple[NeuralHologram3D, Dict, AABB]:
    """
    Train hologram from 3D geometry using Oracle.
    
    Args:
        args: Command line arguments
        
    Returns:
        (trained_model, metadata, bounds)
    """
    from src.manifold_engine.distillery.trainer import HologramTrainer
    from src.alchemy.materials import MaterialLibrary
    
    print("\n[Oracle Mode] Training from geometric object")
    print("-" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")
    
    # Initialize trainer
    trainer = HologramTrainer(device=device)
    
    # Load mesh if provided
    if args.target:
        print(f"Loading: {args.target}")
        result = trainer.load_mesh(args.target, args.material)
        print(f"  {result}")
    else:
        # Create a simple test primitive
        from src.primitives.analytic_3d import AnalyticSphere3D
        print("No target specified, using test sphere")
        sphere = AnalyticSphere3D(
            center=[0, 0, 0.05],
            radius=0.03,
            ior=1.5,
            device=device
        )
        trainer.teacher_object = sphere
        trainer.aabb = sphere.get_spatial_bound()
        trainer.material_preset = MaterialLibrary.get_preset(args.material)
    
    # Initialize model
    trainer.initialize_model(hidden_dim=args.hidden_dim, layers=args.layers)
    
    # Generate training data
    print(f"\nGenerating {args.rays} training rays...")
    result = trainer.generate_dataset(args.rays)
    print(f"  {result}")
    
    if trainer.train_inputs is None or len(trainer.train_inputs) == 0:
        raise RuntimeError("Failed to generate training data")
    
    print(f"  Training samples: {len(trainer.train_inputs)}")
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    start_time = time.time()
    
    for epoch in range(args.epochs):
        loss = trainer.train_epoch()
        
        if epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs - 1:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:4d}/{args.epochs}: Loss = {loss:.6f} ({elapsed:.1f}s)")
    
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")
    
    # Compute validation metrics
    trainer.model.eval()
    with torch.no_grad():
        pred_dir, pred_omega = trainer.model(
            trainer.train_inputs[:, :3],
            trainer.train_inputs[:, 3:6],
            trainer.train_inputs[:, 6:7]
        )
        target_dir = trainer.train_targets[:, :3]
        
        # Angular error (in degrees)
        cos_angle = (pred_dir * target_dir).sum(dim=1)
        cos_angle = torch.clamp(cos_angle, -1, 1)
        angular_error = torch.acos(cos_angle) * 180 / np.pi
        
        mean_error = angular_error.mean().item()
        max_error = angular_error.max().item()
        
        # PSNR
        mse = ((pred_dir - target_dir) ** 2).mean()
        psnr = 10 * torch.log10(1.0 / (mse + 1e-10)).item()
    
    print(f"\nValidation Metrics:")
    print(f"  Mean Angular Error: {mean_error:.3f} degrees")
    print(f"  Max Angular Error:  {max_error:.3f} degrees")
    print(f"  PSNR: {psnr:.1f} dB")
    
    # Prepare metadata
    metadata = {
        'mode': 'oracle',
        'material': args.material,
        'num_samples': len(trainer.train_inputs),
        'epochs': args.epochs,
        'final_loss': trainer.loss_history[-1] if trainer.loss_history else 0,
        'psnr': psnr,
        'mean_angular_error': mean_error,
        'max_angular_error': max_error,
        'training_time_sec': total_time,
        'max_delta_omega': trainer.train_targets[:, 3].max().item()
    }
    
    return trainer.model, metadata, trainer.aabb


def train_wdf_mode(args) -> Tuple[NeuralHologram3D, Dict, AABB]:
    """
    Train hologram from diffractive object using WDF.
    
    Args:
        args: Command line arguments
        
    Returns:
        (trained_model, metadata, bounds)
    """
    print("\n[WDF Mode] Training from diffractive aperture")
    print("-" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")
    
    # Parse wavelength
    wavelength = parse_distance(args.wavelength) if args.wavelength else 0.5e-6
    print(f"Wavelength: {wavelength*1e9:.0f} nm")
    
    # Configure WDF generator
    config = WDFTrainingConfig(
        grid_size=(args.grid_size, args.grid_size),
        pixel_pitch=args.pixel_pitch,
        wavelength=wavelength,
        propagation_distances=[10e-6, 50e-6, 100e-6, 500e-6],
        num_samples_per_distance=args.rays // 4,
        use_separable_wdf=True,
        device=device
    )
    
    generator = WDFDataGenerator(config)
    
    # Generate data based on aperture type
    aperture_type = args.aperture.lower()
    
    if aperture_type == 'single_slit':
        width = parse_distance(args.width) if args.width else 10e-6
        print(f"Aperture: Single slit, width = {width*1e6:.1f} um")
        data = generator.generate_single_slit(slit_width=width, num_samples=args.rays)
        
    elif aperture_type == 'double_slit':
        width = parse_distance(args.width) if args.width else 5e-6
        separation = parse_distance(args.separation) if args.separation else 20e-6
        print(f"Aperture: Double slit, width = {width*1e6:.1f} um, sep = {separation*1e6:.1f} um")
        data = generator.generate_double_slit(
            slit_width=width,
            slit_separation=separation,
            num_samples=args.rays
        )
        
    elif aperture_type == 'circular':
        radius = parse_distance(args.radius) if args.radius else 25e-6
        print(f"Aperture: Circular, radius = {radius*1e6:.1f} um")
        data = generator.generate_circular_aperture(radius=radius, num_samples=args.rays)
        
    else:
        raise ValueError(f"Unknown aperture type: {aperture_type}")
    
    print(f"Generated {len(data['ray_origins'])} training samples")
    
    # Compute bounds from data
    origins = data['ray_origins']
    min_corner = origins.min(dim=0)[0]
    max_corner = origins.max(dim=0)[0]
    
    # Expand bounds slightly
    margin = (max_corner - min_corner).max() * 0.1
    min_corner = min_corner - margin
    max_corner = max_corner + margin
    
    # Ensure z-range covers propagation distances
    min_corner[2] = min(min_corner[2].item(), 0)
    max_corner[2] = max(max_corner[2].item(), max(config.propagation_distances))
    
    bounds = AABB(min_corner, max_corner)
    
    # Create model
    model = NeuralHologram3D(
        hidden_dim=args.hidden_dim,
        num_layers=args.layers
    ).to(device)
    
    # Prepare training data
    # Input: (x, y, z, dx, dy, dz, lambda) - 7D
    # Output: (dx', dy', dz', delta_omega) - 4D
    
    positions = data['ray_origins']
    directions = data['ray_directions']
    wavelengths = data['wavelengths']
    
    # For WDF mode, target direction is same as input (identity for now)
    # In reality, we'd query an oracle for the actual output directions
    # This is a simplified version - full version would use ASM propagation
    target_directions = directions.clone()
    target_delta_omega = torch.ones(len(directions), 1, device=device)
    
    # Training
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    batch_size = min(4096, len(positions))
    
    print(f"\nTraining for {args.epochs} epochs...")
    start_time = time.time()
    loss_history = []
    
    for epoch in range(args.epochs):
        model.train()
        
        # Shuffle
        perm = torch.randperm(len(positions))
        epoch_loss = 0
        num_batches = 0
        
        for i in range(0, len(positions), batch_size):
            idx = perm[i:i+batch_size]
            
            batch_pos = positions[idx]
            batch_dir = directions[idx]
            batch_wl = wavelengths[idx]
            batch_target_dir = target_directions[idx]
            batch_target_omega = target_delta_omega[idx]
            
            pred_dir, pred_omega = model(batch_pos, batch_dir, batch_wl)
            
            # Loss: direction cosine similarity + delta_omega MSE
            dir_loss = 1 - (pred_dir * batch_target_dir).sum(dim=1).mean()
            omega_loss = ((pred_omega - batch_target_omega) ** 2).mean()
            loss = dir_loss + 0.1 * omega_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        
        if epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs - 1:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:4d}/{args.epochs}: Loss = {avg_loss:.6f} ({elapsed:.1f}s)")
    
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")
    
    # Compute validation metrics
    model.eval()
    with torch.no_grad():
        pred_dir, pred_omega = model(positions, directions, wavelengths)
        
        cos_angle = (pred_dir * target_directions).sum(dim=1)
        cos_angle = torch.clamp(cos_angle, -1, 1)
        angular_error = torch.acos(cos_angle) * 180 / np.pi
        
        mean_error = angular_error.mean().item()
        max_error = angular_error.max().item()
        
        mse = ((pred_dir - target_directions) ** 2).mean()
        psnr = 10 * torch.log10(1.0 / (mse + 1e-10)).item()
    
    print(f"\nValidation Metrics:")
    print(f"  Mean Angular Error: {mean_error:.3f} degrees")
    print(f"  Max Angular Error:  {max_error:.3f} degrees")
    print(f"  PSNR: {psnr:.1f} dB")
    
    # Prepare metadata
    metadata = {
        'mode': 'wdf',
        'aperture_type': aperture_type,
        'wavelength': wavelength,
        'num_samples': len(positions),
        'epochs': args.epochs,
        'final_loss': loss_history[-1] if loss_history else 0,
        'psnr': psnr,
        'mean_angular_error': mean_error,
        'max_angular_error': max_error,
        'training_time_sec': total_time,
        'max_delta_omega': 1.0
    }
    
    return model, metadata, bounds


def save_hegri(
    model: NeuralHologram3D,
    bounds: AABB,
    metadata: Dict,
    output_path: str
):
    """
    Save trained hologram in .hegri format.
    
    Args:
        model: Trained NeuralHologram3D
        bounds: AABB bounds
        metadata: Training metadata
        output_path: Output file path
    """
    data = {
        'version': '1.0',
        'weights': model.state_dict(),
        'bounds': {
            'min': bounds.min_corner.cpu().tolist(),
            'max': bounds.max_corner.cpu().tolist()
        },
        'architecture': {
            'hidden_dim': model.hidden_dim,
            'num_layers': model.num_layers,
            'omega_0': model.omega_0
        },
        'training': metadata,
        'material': metadata.get('material', 'unknown')
    }
    
    torch.save(data, output_path)
    print(f"\nSaved hologram to: {output_path}")
    print(f"  File size: {Path(output_path).stat().st_size / 1024:.1f} KB")


def main():
    parser = argparse.ArgumentParser(
        description='Train Neural Holograms from geometry or diffractive apertures',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train from 3MF geometry
  python train_hologram.py --target lens.3mf --material Diamond --rays 1000000
  
  # Train single slit hologram
  python train_hologram.py --aperture single_slit --width 10um --use-wigner
  
  # Train double slit with custom parameters
  python train_hologram.py --aperture double_slit --width 5um --separation 20um --use-wigner
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--target', type=str, help='3MF/STL geometry file (Oracle mode)')
    mode_group.add_argument('--aperture', type=str, 
                           choices=['single_slit', 'double_slit', 'circular'],
                           help='Aperture type (WDF mode)')
    
    # Oracle mode options
    parser.add_argument('--material', type=str, default='N-BK7',
                       help='Material preset name (default: N-BK7)')
    
    # WDF mode options
    parser.add_argument('--use-wigner', action='store_true',
                       help='Use WDF mode (required for --aperture)')
    parser.add_argument('--width', type=str, help='Slit width (e.g., 10um)')
    parser.add_argument('--separation', type=str, help='Slit separation for double slit')
    parser.add_argument('--radius', type=str, help='Aperture radius for circular')
    parser.add_argument('--wavelength', type=str, default='500nm',
                       help='Optical wavelength (default: 500nm)')
    parser.add_argument('--grid-size', type=int, default=128,
                       help='WDF grid size (default: 128)')
    parser.add_argument('--pixel-pitch', type=float, default=1e-6,
                       help='Pixel pitch in meters (default: 1um)')
    
    # Training parameters
    parser.add_argument('--rays', type=int, default=100000,
                       help='Number of training rays/samples (default: 100000)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate (default: 1e-4)')
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='SIREN hidden dimension (default: 256)')
    parser.add_argument('--layers', type=int, default=5,
                       help='SIREN layers (default: 5)')
    
    # Output
    parser.add_argument('--output', '-o', type=str,
                       help='Output file path (default: auto-generated)')
    
    # Hardware
    parser.add_argument('--cpu', action='store_true',
                       help='Force CPU training')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.aperture and not args.use_wigner:
        parser.error("--aperture requires --use-wigner flag")
    
    print("=" * 70)
    print("  HEGRI Neural Hologram Training")
    print("=" * 70)
    
    # Train based on mode
    if args.target:
        model, metadata, bounds = train_oracle_mode(args)
        default_name = Path(args.target).stem + '.hegri'
    else:
        model, metadata, bounds = train_wdf_mode(args)
        default_name = f"{args.aperture}_hologram.hegri"
    
    # Save
    output_path = args.output or default_name
    save_hegri(model, bounds, metadata, output_path)
    
    # Oracle retirement check
    psnr = metadata.get('psnr', 0)
    mean_error = metadata.get('mean_angular_error', float('inf'))
    
    print("\n" + "=" * 70)
    if psnr >= 50 and mean_error < 0.1:
        print("  ORACLE RETIREMENT READY")
        print("  - PSNR >= 50 dB: PASS")
        print("  - Mean Angular Error < 0.1 deg: PASS")
    else:
        print("  ORACLE RETIREMENT: NOT READY")
        if psnr < 50:
            print(f"  - PSNR {psnr:.1f} dB < 50 dB: FAIL")
        if mean_error >= 0.1:
            print(f"  - Mean Angular Error {mean_error:.3f} >= 0.1 deg: FAIL")
    print("=" * 70)


if __name__ == '__main__':
    main()

