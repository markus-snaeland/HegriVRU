"""
Compound Primitive Visualizer
=============================

Loads a .3mf asset via the Alchemy ingestion stack, decomposes it into
convex sub-volumes, and renders each convex part with a unique color so
we can inspect how the compound object is filled.
"""

import argparse
import logging
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alchemy.ingestion import ThreeMFImporter
from src.primitives.composite import CompositePrimitive
from src.primitives.material_compound import MaterialCompoundPrimitive
from src.primitives.convex_polyhedron import ConvexPolyhedronPrimitive

logger = logging.getLogger("hegri.visualizer")
logging.basicConfig(level=logging.INFO)


def collect_convex_primitives(root) -> List[ConvexPolyhedronPrimitive]:
    """Flatten any composite/compound structure down to convex parts."""

    convex_parts: List[ConvexPolyhedronPrimitive] = []

    def _visit(node):
        if isinstance(node, CompositePrimitive):
            for child in node.primitives:
                _visit(child)
        elif isinstance(node, MaterialCompoundPrimitive):
            convex_parts.extend(node.children)
        elif isinstance(node, ConvexPolyhedronPrimitive):
            convex_parts.append(node)
        else:
            raise TypeError(f"Unsupported primitive type: {type(node)}")

    _visit(root)
    return convex_parts


def set_axes_equal(ax, mins: np.ndarray, maxs: np.ndarray):
    """Scale all axes equally so geometry is not skewed."""

    spans = maxs - mins
    max_span = spans.max()
    mid = (maxs + mins) / 2.0
    for axis, center in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], mid):
        axis(center - max_span / 2.0, center + max_span / 2.0)


def visualize(parts: List[ConvexPolyhedronPrimitive], output: Path):
    if not parts:
        logger.error("No convex primitives to visualize.")
        return

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"Compound Visualization ({len(parts)} parts)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    cmap = plt.get_cmap("viridis", len(parts))

    all_vertices = []
    for idx, prim in enumerate(parts):
        verts = prim.vertices.detach().cpu().numpy()
        faces = prim.face_indices.detach().cpu().numpy()
        polys = verts[faces]
        color = cmap(idx / max(len(parts) - 1, 1))
        collection = Poly3DCollection(polys, facecolor=color, edgecolor="k", linewidths=0.2, alpha=0.6)
        ax.add_collection3d(collection)
        centroid = verts.mean(axis=0)
        ax.text(*centroid, str(idx), color="black", fontsize=8)
        all_vertices.append(verts)

    stacked = np.vstack(all_vertices)
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    set_axes_equal(ax, mins, maxs)

    ax.view_init(elev=20, azim=35)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    logger.info("Saved compound visualization to %s", output)


def main():
    parser = argparse.ArgumentParser(description="Visualize convex decomposition of a 3MF asset.")
    parser.add_argument("asset", type=Path, help="Path to the .3mf file to visualize.")
    parser.add_argument("-o", "--output", type=Path, default=Path("compound_visualization.png"), help="Image file to write.")
    parser.add_argument("--device", default="cpu", help="Torch device for ingestion (default: cpu).")
    parser.add_argument("--no-decompose", action="store_true", help="Skip convex decomposition (assumes mesh is already convex).")
    args = parser.parse_args()

    if not args.asset.exists():
        raise FileNotFoundError(f"Asset not found: {args.asset}")

    importer = ThreeMFImporter(device=args.device)
    logger.info("Loading %s", args.asset)
    primitive = importer.load(str(args.asset), decompose=not args.no_decompose)

    parts = collect_convex_primitives(primitive)
    logger.info("Collected %d convex primitives", len(parts))
    visualize(parts, args.output)


if __name__ == "__main__":
    main()
