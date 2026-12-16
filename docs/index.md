# Eikonax

Eikonax is a pure-Python implementation of a solver for the anisotropic eikonal equation on triangulated meshes. In particular, it focuses on domains $\Omega$ either in 2D Euclidean space, or 2D manifolds in 3D Euclidean space. For a given, space-dependent parameter tensor field $\mathbf{M}$, and a set $\Gamma$ of initially active points, Eikonax computes the arrival times $u$ according to

$$
\begin{gather*}
\sqrt{\big(\nabla u(\mathbf{x}),\mathbf{M}(\mathbf{x})\nabla u(\mathbf{x})\big)} = 1,\quad \mathbf{x}\in\Omega, \\
\nabla u(\mathbf{x}) \cdot \mathbf{n}(\mathbf{x}) \geq 0,\quad \mathbf{x}\in\partial\Omega, \\
u(\mathbf{x}_0) = u_0,\quad \mathbf{x}_0 \in \Gamma.
\end{gather*}
$$

The iterative solver is based on *Godunov-type upwinding* and employs global *Jacobi updates*, which can be efficiently ported to SIMD architectures.
In addition, Eikonax implements an efficient algorithm for the evaluation of *parametric derivatives*, meaning the derivative of the solution vector with respect to the parameter tensor field, $\frac{du}{d\mathbf{M}}$. More precisely, we assume that the tensor field is parameterized through some vector $\mathbf{m}$, such that we compute $\frac{du}{d\mathbf{m}} = \frac{du}{d\mathbf{M}}\frac{d\mathbf{M}}{d\mathbf{m}}$. This makes Eikonax particularly suitable for the inverse problem setting, where derivative information is typically indispensable for efficient solution procedures.
Through exploitation of causality in the forward solution, Eikonax can compute these derivatives through discrete adjoints on timescales much smaller than those for the forward solve.

### Key Features
:material-checkbox-marked-circle-outline: &nbsp; **Supports anisotropic conductivity tensors** <br>
:material-checkbox-marked-circle-outline: &nbsp; **Works on irregular meshes** <br>
:material-checkbox-marked-circle-outline: &nbsp; **GPU offloading of performance-relevant computations** <br>
:material-checkbox-marked-circle-outline: &nbsp; **Super fast derivatives through causality-informed adjoints**

<br>

!!! tip "The JAX in Eikonax"
    Eikonax is mainly based on the [JAX](https://jax.readthedocs.io/en/latest/) software library. This allows for GPU offloading of relevant computations. In addition, Eikonax makes extensive use of JAX's just-in-time compilation and automatic differentiation capabilities.

!!! note "Requirements and precision"
    Eikonax requires Python 3.14 or newer and computes in single precision (`float32`) by design, also if the `jax_enable_x64` flag of JAX is set. Double precision is not supported.

## Installation

Eikonax is not distributed via pip. We use the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment. Clone the repository and set up the default environment (tests and linting) in the project root directory:
```bash
git clone https://github.com/maximilian-kruse/Eikonax.git
cd Eikonax
pixi install
```
Further environments exist for the documentation (`docs`), the notebooks (`examples`), and for everything together (`all`), e.g., `pixi install -e all`.

!!! warning "GPU support"
    The pixi environments install the CPU build of JAX from conda-forge. GPU offloading requires a CUDA build of `jaxlib`, which is not part of the default environments. Without it, all computations run on the CPU.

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

## Documentation

#### API Reference

The API reference contains detailed explanations of all software components of Eikonax, and how to use them.

#### Examples

We provide tutorials as Jupyter notebooks in our Github repository. The [Forward Solver](https://github.com/maximilian-kruse/Eikonax/blob/main/examples/forward_solver.ipynb) notebook explains in detail how to set up Eikonax for solving the eikonal equation. [Parametric Derivatives](https://github.com/maximilian-kruse/Eikonax/blob/main/examples/parametric_derivatives.ipynb) demonstrates how to differentiate the solver, given a computed forward solution.

## License

Eikonax is released under the [MIT License](https://github.com/maximilian-kruse/Eikonax/blob/main/LICENSE).
