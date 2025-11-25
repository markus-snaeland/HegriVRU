"""
Test CompositePrimitive to verify it returns correct closest intersection.
"""

import torch
from HegriVRU.primitives.analytic_3d import AnalyticSphere3D
from HegriVRU.primitives.composite import CompositePrimitive

# Create two spheres at different depths
sphere1 = AnalyticSphere3D(center=[0.0, 0.0, 10.0], radius=1.0, ior=1.5)
sphere2 = AnalyticSphere3D(center=[0.0, 0.0, 15.0], radius=1.0, ior=1.5)

composite = CompositePrimitive(primitives=[sphere1, sphere2])

# Test ray that hits both spheres (along z-axis)
x = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
omega = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
wavelength = torch.tensor([[0.5]], dtype=torch.float32)

print("="*60)
print("Test: Ray along z-axis hits both spheres")
print("="*60)

# Query individual spheres
print("\n[Sphere 1] center=[0, 0, 10], radius=1")
next_dir1, delta1, normal1, t1, hit1 = sphere1.query_routing_analytic(x, omega, wavelength)
print(f"  Hit: {hit1.item()}, t: {t1.item():.3f}")

print("\n[Sphere 2] center=[0, 0, 15], radius=1")
next_dir2, delta2, normal2, t2, hit2 = sphere2.query_routing_analytic(x, omega, wavelength)
print(f"  Hit: {hit2.item()}, t: {t2.item():.3f}")

# Query composite
print("\n[Composite] Should return closest hit (sphere 1)")
next_dir_c, delta_c, normal_c, t_c, hit_c = composite.query_routing_analytic(x, omega, wavelength)
print(f"  Hit: {hit_c.item()}, t: {t_c.item():.3f}")

# Verify
expected_t = t1.item()  # Should be sphere 1
actual_t = t_c.item()

print("\n" + "="*60)
if abs(actual_t - expected_t) < 0.01:
    print("✅ PASS: Composite returned closest intersection")
else:
    print(f"❌ FAIL: Expected t={expected_t:.3f}, got t={actual_t:.3f}")
print("="*60)

# Test 2: Multiple rays at different angles
print("\n" + "="*60)
print("Test 2: Multiple rays hitting different spheres")
print("="*60)

# Ray 1: straight (hits sphere 1 first)
# Ray 2: angled to miss sphere 1, hit sphere 2
x = torch.tensor([
    [0.0, 0.0, 0.0],  # Ray 1
    [0.0, 0.0, 0.0],  # Ray 2
    [2.0, 0.0, 8.0],  # Ray 3: starts between spheres, pointing forward
], dtype=torch.float32)

omega = torch.tensor([
    [0.0, 0.0, 1.0],   # Ray 1: straight
    [0.15, 0.0, 1.0],  # Ray 2: angled (should miss sphere 1)
    [0.0, 0.0, 1.0],   # Ray 3: straight from midpoint
], dtype=torch.float32)
omega = omega / torch.norm(omega, dim=1, keepdim=True)  # Normalize

wavelength = torch.full((3, 1), 0.5, dtype=torch.float32)

next_dir_c, delta_c, normal_c, t_c, hit_c = composite.query_routing_analytic(x, omega, wavelength)

print("\nResults:")
for i in range(3):
    if hit_c[i]:
        intersection_z = x[i, 2] + t_c[i].item() * omega[i, 2]
        print(f"  Ray {i+1}: Hit={hit_c[i].item()}, t={t_c[i].item():.3f}, z_intersection={intersection_z.item():.3f}")
    else:
        print(f"  Ray {i+1}: No hit")

# Expected:
# Ray 1: Should hit sphere 1 (z≈9)
# Ray 2: Should hit sphere 2 (z≈14) or maybe sphere 1 depending on angle
# Ray 3: Should hit sphere 2 (z≈14)

print("\n✅ Visual inspection needed - check if intersection z values make sense")
print("="*60)
