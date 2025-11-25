import torch
import taichi as ti
import math
from torch import nn

ti.init(arch=ti.gpu)

# ========================================
# CONFIG
# ========================================
RES = 1024
screen = ti.Vector.field(3, dtype=ti.f32, shape=(RES, RES))
gui = ti.GUI("Manifold-2D — The Oracle", (RES, RES))

# ========================================
# PRIMITIVE BASE
# ========================================
class Primitive:
    def __init__(self, pos, params, latent=0.0):
        self.pos = torch.tensor(pos, dtype=torch.float32)
        self.params = params      # e.g. radius, n(r), etc.
        self.z = latent           # latent code for material

    def sdf(self, x, y):           # → Φ(x,y)
        raise NotImplementedError

    def route(self, x, y, theta_in):   # → theta_out, delta_theta
        raise NotImplementedError

    def material(self, x, y):      # → refractive index at point
        raise NotImplementedError

    def angular_stability(self, x, y):  # → δθ(x,y)
        raise NotImplementedError


# ========================================
# ANALYTIC CIRCLE (Homogeneous or GRIN)
# ========================================
class Circle(Primitive):
    def __init__(self, pos, radius, n_center=1.5, n_edge=1.0, latent=0.0):
        super().__init__(pos, (radius, n_center, n_edge), latent)
        self.r = radius
        self.n_center = n_center
        self.n_edge = n_edge

    def sdf(self, x, y):
        p = torch.stack([x - self.pos[0], y - self.pos[1]])
        return torch.norm(p, dim=0) - self.r

    def material(self, x, y):
        # Radial GRIN: quadratic drop
        d = torch.sqrt((x - self.pos[0])**2 + (y - self.pos[1])**2)
        n = self.n_center - (self.n_center - self.n_edge) * (d / self.r)**2
        return torch.clamp(n, 1.0, 3.0)

    def route(self, x, y, theta_in):
        px = x - self.pos[0]
        py = y - self.pos[1]
        r = torch.sqrt(px**2 + py**2)
        if r >= self.r - 1e-6:
            return theta_in, 0.0  # outside

        n = self.material(x, y)
        cos_i = -((px * torch.cos(theta_in) + py * torch.sin(theta_in)) / r)
        sin2_i = 1.0 - cos_i**2
        sin2_t = sin2_i / (n * n)

        if sin2_t >= 1.0:
            # TIR
            theta_out = theta_in + math.pi - 2 * torch.atan2(py, px)
            return theta_out % (2*math.pi), 100.0  # huge δθ

        cos_t = torch.sqrt(1.0 - sin2_t)
        theta_out = torch.atan2(py, px) + torch.asin(sin2_t**0.5) * torch.sign(cos_i)
        theta_out = theta_out % (2*math.pi)

        # Angular stability: how fast direction changes per mm
        delta_theta = abs(n - 1.0) / (r + 1e-6) * torch.sin(torch.acos(cos_i))
        return theta_out, delta_theta

    def angular_stability(self, x, y):
        r = torch.sqrt((x - self.pos[0])**2 + (y - self.pos[1])**2)
        n = self.material(x, y)
        return torch.abs(n - 1.0) / (r + 0.01) * 10.0  # visual scaling


# ========================================
# CSG TREE
# ========================================
class CSGNode:
    def __init__(self, prim=None, op=None, left=None, right=None):
        self.prim = prim
        self.op = op        # 'union', 'subtract', 'intersect'
        self.left = left
        self.right = right

    def sdf(self, x, y):
        if self.prim:
            return self.prim.sdf(x, y)
        a = self.left.sdf(x, y)
        b = self.right.sdf(x, y)
        if self.op == 'union':
            return torch.min(a, b)
        if self.op == 'subtract':
            return torch.max(a, -b)
        if self.op == 'intersect':
            return torch.max(a, b)

    def owner(self, x, y):
        # Returns primitive that owns this point
        if self.prim:
            return self.prim
        a = self.left.sdf(x, y)
        b = self.right.sdf(x, y)
        if self.op == 'union':
            return self.left.owner(x, y) if a < b else self.right.owner(x, y)
        if self.op == 'subtract':
            return self.left.owner(x, y)
        if self.op == 'intersect':
            return self.left.owner(x, y) if a > b else self.right.owner(x, y)


# ========================================
# SCENE: The Impossible Lens
# ========================================
diamond = Circle((0.0, 0.0), 0.6, n_center=2.4, n_edge=2.4, latent=0.3)
lens = Circle((0.15, 0.0), 0.25, n_center=1.8, n_edge=1.3, latent=0.8)  # GRIN
prism = Circle((-0.3, 0.1), 0.3, n_center=1.6, n_edge=1.0)

# CSG: (diamond - lens) ∪ prism
tree = CSGNode(
    op='union',
    left=CSGNode(op='subtract', left=CSGNode(prim=diamond), right=CSGNode(prim=lens)),
    right=CSGNode(prim=prism)
)

# ========================================
# MAIN LOOP — The Oracle Awakens
# ========================================
mode = 0  # 0=sdf, 1=δθ, 2=flow lines, 3=material

while gui.running:
    mx, my = gui.get_cursor_pos()
    mx = (mx - 0.5) * 2.0
    my = (my - 0.5) * 2.0

    # Drag lens with mouse
    lens.pos[0] = mx
    lens.pos[1] = my

    for i in range(RES):
        for j in range(RES):
            x = (i / RES - 0.5) * 2.0
            y = (j / RES - 0.5) * 2.0

            phi = tree.sdf(torch.tensor(x), torch.tensor(y))
            owner = tree.owner(torch.tensor(x), torch.tensor(y)) if phi <= 0 else None

            if mode == 0:  # SDF
                col = ti.Vector([0.5 + 0.5 * ti.tanh(-phi * 20), 0.3, 0.8])
            elif mode == 1 and owner:  # δθ
                dtheta = owner.angular_stability(torch.tensor(x), torch.tensor(y))
                col = ti.Vector([dtheta*5, 0.0, 1.0 - dtheta*3])
            elif mode == 3 and owner:  # latent material viz
                z = owner.z
                col = ti.Vector([z, 0.5 + 0.5*z, 1.0 - z])
            else:
                col = ti.Vector([0.1, 0.1, 0.1])

            if phi <= 0:
                col = col.lerp(ti.Vector([1, 0.9, 0.7]), 0.6)

            screen[i, j] = col

    # Draw flow lines
    if mode == 2:
        for _ in range(40):
            x = -1.0 + ti.random() * 0.3
            y = -0.8 + ti.random() * 1.6
            theta = 0.0  # parallel rays
            for step in range(300):
                phi = tree.sdf(torch.tensor(x), torch.tensor(y))
                if phi > 0:
                    break
                owner = tree.owner(torch.tensor(x), torch.tensor(y))
                theta, _ = owner.route(torch.tensor(x), torch.tensor(y), theta)
                x += math.cos(theta) * 0.003
                y += math.sin(theta) * 0.003
                ix = int((x + 1.0) * RES / 2)
                iy = int((y + 1.0) * RES / 2)
                if 0 <= ix < RES and 0 <= iy < RES:
                    screen[ix, iy] = ti.Vector([1, 0.3, 0.1])

    gui.set_image(screen.to_numpy()[:, :, ::-1])
    gui.show()

    keys = gui.get_events(ti.GUI.PRESS)
    for e in keys:
        if e.key == '1': mode = 0
        if e.key == '2': mode = 1
        if e.key == '3': mode = 3
        if e.key == '4': mode = 2