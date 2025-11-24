---
applyTo: '**'
description: The Manifold-3D "Cheat Sheet" - Core Philosophy and Architecture
lastOptimized: '2025-11-24T15:16:06.684346+00:00'
entryCount: 1
optimizationVersion: 1
autoOptimize: true
sizeThreshold: 50000
entryThreshold: 20
timeThreshold: 7
---
# The Manifold-3D "Cheat Sheet"

## Philosophy
**Stop simulating physics. Start compressing answers.**

## 1. The Big Idea
Traditional rendering calculates $1,000,000$ rays to find the $100$ that matter.
We only calculate the $100$.
We treat an object not as a shape, but as a **Black Box** that takes light in and spits light out. We pre-calculate (bake) this behavior so runtime is instant.

## 2. The Core Mechanism: "The Manifold"
**Problem:** A neural network can't learn every possible light ray in the universe.
**Solution:** The Contribution Manifold.
**Action:** Before training, we shoot rays backwards from the camera. If a ray hits the object, we mark that spot as "Important."
**Result:** We only train the network on the "Important" spots. We ignore the 99% of the object the camera can't see or reach.

## 3. The Unit of Physics: "The WavePacket"
**Don't use Rays.** Rays are infinitely thin lines. They are dangerous because they miss things.
**Use Cones (WavePackets).** Think of a laser pointer getting wider over distance.
**Why?** If the cone hits a sharp edge, it splits or gets wider. This tells us we have an "Error."
**The Ticket Price:** The wider the cone gets (Divergence), the more "expensive" that pixel is. We spend more compute power there. This is automatic quality control.

## 4. The Workflow (Discovery $\to$ Distillation $\to$ Query)

### Phase 1: Discovery (The Map)
**Action:** Trace cones from the camera to the object.
**Output:** A list of valid input vectors $(x, y, z, \theta, \phi)$ that actually matter. This is the **Manifold Mask**.

### Phase 2: Distillation (The Brain)
**Action:** Train a Neural Network (SIREN) or fill a Texture 3D.
**Task:** "Memorize this: When light enters at A, it exits at B."
**Constraint:** Only learn the data points found in Phase 1.

### Phase 3: Runtime (The Cheat)
**Action:** When a game runs, do not calculate physics.
**Method:** Look up the answer in the Neural Network/Texture.
**Speed:** It is $O(1)$. It takes the same time to render a glass dragon as it does a glass cube.

## 5. Summary for the Agent
1. **Reverse Trace** to find the mask.
2. **Calculate Physics (Snell's Law)** only inside the mask.
3. **Train/Bake** the results into a Lookup Table.
4. **Runtime** is just reading from that table.

**The Golden Rule:** If the camera can't see it, it doesn't exist. Do not simulate it.
