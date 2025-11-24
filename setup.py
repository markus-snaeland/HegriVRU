from setuptools import setup, find_packages

setup(
    name="hegrivru",
    version="1.0.0",
    description="HegriVRU: Deterministic Volumetric Rendering via Holographic Distillation",
    author="Markus",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "matplotlib>=3.7.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "black>=23.3.0", "mypy>=1.4.0"],
        "interactive": ["taichi>=1.6.0", "jupyter>=1.0.0"],
    },
    python_requires=">=3.10",
)
