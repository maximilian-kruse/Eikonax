# Eikonax

**A Fully Differentiable Solver for the Anisotropic Eikonal Equation on Triangulated Meshes**

Eikonax is a pure-Python implementation of a solver for the anisotropic eikonal equation on triangulated meshes. In particular, it focuses on domains $\Omega$ either in 2D Euclidean space, or 2D manifolds in 3D Euclidean space. For a given, space-dependent parameter tensor field $\mathbf{M}$, and a set $\Gamma$ of initially active points, Eikonax computes the arrival times $u$ according to

\begin{gather*}
\sqrt{\big(\nabla u(\mathbf{x}),\mathbf{M}(\mathbf{x})\nabla u(\mathbf{x})\big)} = 1,\quad \mathbf{x}\in\Omega, \\
\nabla u(\mathbf{x}) \cdot \mathbf{n}(\mathbf{x}) \geq 0,\quad \mathbf{x}\in\partial\Omega, \\
u(\mathbf{x}_0) = u_0,\quad \mathbf{x}_0 \in \Gamma.
\end{gather*}

The iterative solver is based on *Godunov-type upwinding* and employs global *Jacobi updates*, which can be efficiently ported to SIMD architectures.
In addition, Eikonax implements an efficient algorithm for the evaluation of *parametric derivatives*, meaning the derivative of the solution vector with respect to the parameter tensor field, $\frac{du}{d\mathbf{M}}$. More precisely, we assume that the tensor field is parameterized through some vector $\mathbf{m}$, such that we compute $\frac{du}{d\mathbf{m}} = \frac{du}{d\mathbf{M}}\frac{d\mathbf{M}}{d\mathbf{m}}$. This makes Eikonax particularly suitable for the inverse problem setting, where derivative information is typically indispensable for efficient solution procedures.
Through exploitation of causality in the forward solution, Eikonax can compute these derivatives through discrete adjoints on timescales much smaller than those for the forward solve.

## Key Features

- **Supports anisotropic conductivity tensors**
- **Works on irregular meshes**
- **GPU offloading of performance-relevant computations**
- **Super fast derivatives through causality-informed adjoints**

:::{tip}
**The JAX in Eikonax.** Eikonax is mainly based on the [JAX](https://jax.readthedocs.io/en/latest/) software library. This allows for GPU offloading of relevant computations. In addition, Eikonax makes extensive use of JAX's just-in-time compilation and automatic differentiation capabilities.
:::

:::{note}
**Requirements and precision.** Eikonax requires Python 3.14 or newer and computes in single precision (`float32`) by design, also if the `jax_enable_x64` flag of JAX is set. Double precision is not supported.
:::

## Installation

Eikonax is not distributed via pip. We use the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment. Clone the repository and set up the default environment (tests and linting) in the project root directory:

```bash
git clone https://github.com/maximilian-kruse/Eikonax.git
cd Eikonax
pixi install
```

Further environments exist for the documentation (`docs`), the notebooks (`examples`), and for everything together (`all`), e.g., `pixi install -e all`.

:::{warning}
**GPU support.** The pixi environments install the CPU build of JAX from conda-forge. GPU offloading requires a CUDA build of `jaxlib`, which is not part of the default environments. Without it, all computations run on the CPU.
:::

## Documentation

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} {octicon}`rocket;1.4em;card-icon` Forward Solver
:link: tutorials/forward_solver
:link-type: doc
:class-card: eikonax-card

Set up Eikonax and solve the eikonal equation on a triangulated domain.
:::

:::{grid-item-card} {octicon}`graph;1.4em;card-icon` Parametric Derivatives
:link: tutorials/parametric_derivatives
:link-type: doc
:class-card: eikonax-card

Differentiate the solver with respect to the tensor field parameters.
:::

:::{grid-item-card} {octicon}`code-square;1.4em;card-icon` API Reference
:link: api/index
:link-type: doc
:class-card: eikonax-card

Detailed descriptions of all classes and functions in Eikonax.
:::
::::

The tutorials are Jupyter notebooks, which are also available in the [examples folder](https://github.com/maximilian-kruse/Eikonax/tree/main/examples) of the repository.

## Development

Tasks are run with `pixi run`:

| Task | Command |
| --- | --- |
| Tests (2 parallel workers) | `pixi run test` |
| Lint | `pixi run lint` |
| Format | `pixi run format` |
| Build documentation | `pixi run -e docs docs` |
| Serve documentation locally | `pixi run -e docs docs-serve` |

Pre-commit hooks check formatting, linting and file hygiene. Install them once with

```bash
pixi run pre-commit install
```

and run them on all files with `pixi run pre-commit run --all-files`.

## License

Eikonax is released under the [MIT License](https://github.com/maximilian-kruse/Eikonax/blob/main/LICENSE).

```{toctree}
:hidden:
:caption: Tutorials

tutorials/forward_solver
tutorials/parametric_derivatives
```

```{toctree}
:hidden:
:caption: Reference

api/index
```
