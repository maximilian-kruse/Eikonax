![CI](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/Eikonax/ci.yaml?label=CI)
![Docs](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/Eikonax/docs.yaml?label=Docs)
![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fmaximilian-kruse%2FEikonax%2Fmain%2Fpyproject.toml)
![License](https://img.shields.io/github/license/maximilian-kruse/Eikonax)
![JAX](https://img.shields.io/badge/JAX-Accelerated-9cf.svg)
![Beartype](https://github.com/beartype/beartype-assets/raw/main/badge/bear-ified.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

# Eikonax: A Fully Differentiable Solver for the Anisotropic Eikonal Equation

Eikonax is a pure-Python solver for the anisotropic eikonal equation on triangulated meshes, built on [JAX](https://jax.readthedocs.io/en/latest/). It targets 2D domains, either in Euclidean space or as 2D manifolds embedded in 3D. Given a space-dependent parameter tensor field $\mathbf{M}$ and a set of initially active points, Eikonax computes the arrival times $u$ with a Godunov-type upwind scheme and global Jacobi updates.

## Key Features
- **Supports anisotropic conductivity tensors**
- **Works on irregular meshes**
- **GPU offloading of performance-relevant computations** (requires a CUDA build of JAX)
- **Super fast derivatives through causality-informed adjoints**, with respect to the parameters of the tensor field

> [!NOTE]
> Eikonax requires Python 3.14 or newer and computes in single precision (`float32`) by design, also if the `jax_enable_x64` flag of JAX is set. Double precision is not supported.

## Getting Started

Eikonax uses the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment:
```bash
git clone https://github.com/maximilian-kruse/Eikonax.git
cd Eikonax
pixi install
```
For a first example, see the [Forward Solver](https://github.com/maximilian-kruse/Eikonax/blob/main/examples/forward_solver.ipynb) tutorial notebook. Further notebooks are available under [`examples`](https://github.com/maximilian-kruse/Eikonax/tree/main/examples).

## Documentation

The [documentation](https://maximilian-kruse.github.io/Eikonax/) covers the theoretical background, GPU setup, development workflow and the API reference.

## License

Eikonax is released under the [MIT License](LICENSE).
