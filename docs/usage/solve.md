# Forward Solver

In this tutorial, we discuss how to solve the Eikonal equation with Eikonax on a simple square domain of dimension $d=2$.

## Mesh Setup

As a first step, we create a unit square mesh $\Omega = [0,1]^2$, with $n_x = n_y = 100$ discretization points in each dimension, resulting in a total of $N_V=10000$ mesh vertices.
We rely on `scipy`'s `Delaunay` triangulation function:

```py
import numpy as np
from scipy.spatial import Delaunay

mesh_points_x = np.linspace(0, 1, 100)
mesh_points_y = np.linspace(0, 1, 100)
mesh_points = np.column_stack((np.repeat(mesh_points_x, 100), np.tile(mesh_points_y, 100)))
triangulation = Delaunay(mesh_points)

vertices = triangulation.points
simplices = triangulation.simplices
```

`vertices` and `simplices` define the mesh in a canonical form. The first array of shape $N_V\times d$ contains the coordinates of all vertices, with their respective index $i$ defined via their position in the global vector. The second array is of shape $N_S \times 3$, where $N_S = 19602$. The three entries of a simplex $j$, defined by its position in the global vector, contain the indices $i_1, i_2, i_3$ of the vertices that simplex is composed of.

## Tensor Field

Besides the computational domain $\Omega$, we need a tensor field $\mathbf{M}$ characterizing the transport properties within that domain. In this example, we utilize an isotropic field of the form $\mathbf{M}^{-1}(\mathbf{x}) = \frac{1}{f(\mathbf{x})} \mathbf{I}$, where $\mathbf{I}$ is the two-dimensional identity matrix and $f(\mathbf{x})$ is given as

$$
    f(x) = 1 + 10 \exp\big( -50||\mathbf{x} -\bar{\mathbf{x}}||^2 \big) > 0,\quad \bar{\mathbf{x}} = (0.65, 0.65)^T.
$$

We generate that field with through a couple of simple `numpy` operations. The coordinate $\mathbf{x}_i$ for each mesh simples $i$ is set as the center of the respective simplex.
```py
simplex_centers = np.mean(vertices[simplices], axis=1)
inv_speed_values = 1 / (
    1 + 10 * np.exp(-50 * np.linalg.norm(simplex_centers - np.array([[0.65, 0.65]]), axis=-1) ** 2)
)
tensor_field = np.repeat(np.identity(2)[np.newaxis, :, :], simplices.shape[0], axis=0)
tensor_field = np.einsum("i,ijk->ijk", inv_speed_values, tensor_field)
```

The resulting field has a circular region of slow conductivity around the center point $\bar{\mathbf{x}}$:

<figure markdown="span">
  ![Tensor Field](../images/ug_solve_tensorfield.png){ width="700" }
</figure>

!!! info
    We directly generate the inverse field $\mathbf{M}^{-1}$ as input for Eikonax, because the inverse is required to actually solve the eikonal equation. The solver checks that all tensors of this field are finite and positive definite, and raises a `ValueError` otherwise.

## Solver Setup

With the mesh and tensor field, we can now set up the Eikonax solver. This requires the [`preprocessing`][eikonax.preprocessing] and [`solver`][eikonax.solver] modules.

```py
from eikonax import corefunctions, loops, preprocessing, solver
```


To begin with, we process the mesh data given by `vertices` and `simplices` to facilitate a vertex-wise update procedure. Such an update requires for each vertex $i$ information on the adjacent simplices and vertices, respectively. On a general triangulation, the number of adjacent simplices differs between vertices. Therefore, we store this information in a flat list of all pairs of a vertex and an adjacent simplex (*incidences*), without any padding. This results in an array of shape $N_I \times 4$, with $N_I = 3 N_S$ for a triangulation with $N_S$ simplices. The four entries in the last dimension contain the vertex $i$ itself, the two other vertices of the triangle, and the index of the simplex. Rows are sorted by the vertex $i$, such that per-vertex quantities, like the minimum over all updates, can be evaluated with segment operations.

The preprocessing is performed automatically during the initialization of the  [`MeshData`][eikonax.preprocessing.MeshData] object to be used by the solver,
```py
mesh_data = preprocessing.MeshData(vertices, simplices)
```

For a well-defined solution of the eikonal equation, we further require a set of initial sites $\Gamma\subset\Omega$, for which the solution values are known. In Eikonax, an initial site has to be set in the [`InitialSites`][eikonax.preprocessing.InitialSites] object through the index of the respective mesh vertex. Here, we choose $i = 0$ and $u_0 = 0$,
```py
initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
```
At least one site is required, and the vertex indices have to be unique. If several initial sites are given, their values should be compatible, i.e., the arrival time of the wave from another site should not be smaller than the initial value of a site. Otherwise, this site is lowered by the other wave, as the solution is the minimum over all sites.

Lastly, we set up the configuration for the Eikonax solver via the [`SolverData`][eikonax.solver.SolverData] object:
```py
solver_data = solver.SolverData(
    loop=loops.JittedWhileLoop(max_num_iterations=1000, tolerance=1e-8),
    max_value=1000,
    update_rule=corefunctions.HardUpdateRule(),
)
```

The above data class requires some further elaboration, which we give in the following:

- **`loop`** determines the outer loop procedure. Each loop carries exactly the settings it requires. Currently implemented options are:
    1. [`JittedForLoop`][eikonax.loops.JittedForLoop]`(max_num_iterations)`: JIT-compiles with JAX, runs a fixed number of iterations.
    2. [`JittedWhileLoop`][eikonax.loops.JittedWhileLoop]`(max_num_iterations, tolerance)`: JIT-compiles with JAX, runs until `tolerance` is reached or the maximum number of iterations has been performed. The `tolerance` is the absolute difference in supremum norm $||\mathbf{u}^{(k+1)} - \mathbf{u}^{(k)}||$ of two solution vector iterates, according to the global update procedure $\mathbf{u}^{(k+1)} = \mathbf{G}(\mathbf{u}^{(k)})$.
    3. [`NonJittedWhileLoop`][eikonax.loops.NonJittedWhileLoop]`(max_num_iterations, tolerance, log_interval, logger)`: Like `JittedWhileLoop`, but not JIT-compiled, and with log output every `log_interval` iterations through the given [Logger][eikonax.logs.Logger].

        !!! warning
            Non-jitted loops are very slow, and should only be used for small, exploratory runs.

    !!! info
        Reaching `max_num_iterations` before the `tolerance` raises no error, the partial solution is returned. The solver issues a [`ConvergenceWarning`][eikonax.loops.ConvergenceWarning] for the while loops, and the returned [`Solution`][eikonax.solver.Solution] records the outcome: `converged` is `False`, and `tolerance` shows how far the solver is from convergence. Loops with a fixed number of iterations have no convergence criterion, so `converged` is `None` and they never warn.

- **`max_value`** is the value to which all vertices not belonging to the initial active set $\Gamma$ are initialized. For the algorithm to be well defined, this value needs to be larger than any value of the actual solution. Vertices that still have this value after a converged solve are counted in `Solution.num_unreached`, and the solver issues an [`UnreachedVerticesWarning`][eikonax.solver.UnreachedVerticesWarning]. Either `max_value` is too small, and the solution is clipped, or these vertices are not connected to any initial site, e.g., in a disconnected part of the mesh. Without a converged solve, e.g., for a fixed number of iterations, the wave might simply not have arrived yet, and only `num_unreached` is available.
- **`update_rule`** determines how the update parameters $\lambda$ are restricted to the feasible interval $[0, 1]$. Two rules are available:
    1. [`HardUpdateRule`][eikonax.corefunctions.HardUpdateRule]: infeasible parameters are discarded. The update is continuous, but its derivative jumps where a parameter becomes infeasible.
    2. [`SoftUpdateRule`][eikonax.corefunctions.SoftUpdateRule]`(order, cutoff)`: parameters are mapped smoothly to $[0, 1]$ by [`compute_softminmax`][eikonax.corefunctions.compute_softminmax] with order $\kappa$ (`order`). Parameters further than `cutoff` away from $[0, 1]$ are discarded. This makes the update continuously differentiable, at the price of a bias that decreases with the order.

    !!! info
        The same update rule has to be used for the [`PartialDerivator`][eikonax.derivator.PartialDerivator] when computing derivatives of the solution. The [`PartialDerivator`][eikonax.derivator.PartialDerivator] takes it from the solver.

!!! info "Precision"
    Eikonax computes in single precision (`float32`) by design. Inputs are converted, and the solution values and all derivatives are `float32`, also if the `jax_enable_x64` flag of JAX is set. Double precision is not supported.

## Initialization and Run
We can now initialize the Eikonax [`Solver`][eikonax.solver.Solver] object and invoke its [`run`][eikonax.solver.Solver.run] method,
```py
eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
solution = eikonax_solver.run(tensor_field)
```

A successful solver run returns a [`Solution`][eikonax.solver.Solution] data class, which contains the actual solution array, the number of performed iterations, the change between the last two iterates (the reached tolerance), whether the solver `converged`, and the number of vertices that were not reached (`num_unreached`). In our example, the solution of the eikonal equation looks like this:

<figure markdown="span">
  ![Solution](../images/ug_solve_solution.png){ width="700" }
</figure>

We can clearly observe a circular propagation in the regions of constant conductivity, as well as a "dent" for the regions of slower conductivity.
