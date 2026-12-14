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
inv_speed_values = \
    1 / (1 + 10 * np.exp(-50 * np.linalg.norm(simplex_centers - np.array([[0.65, 0.65]]), axis=-1) ** 2))
tensor_field = np.repeat(np.identity(2)[np.newaxis, :, :], simplices.shape[0], axis=0)
tensor_field = np.einsum("i,ijk->ijk", inv_speed_values, tensor_field)
```

The resulting field has a circular region of slow conductivity around the center point $\bar{\mathbf{x}}$:

<figure markdown="span">
  ![Tensor Field](../images/ug_solve_tensorfield.png){ width="700" }
</figure>

!!! info
    We directly generate the inverse field $\mathbf{M}^{-1}$ as input for Eikonax, because the inverse is required to actually solve the eikonal equation.

## Solver Setup

With the mesh and tensor field, we can now set up the Eikonax solver. This requires the [`preprocessing`][eikonax.preprocessing] and [`solver`][eikonax.solver] modules.

```py
from eikonax import corefunctions, preprocessing, solver
```


To begin with, we process the mesh data given by `vertices` and `simplices` to facilitate a vertex-wise update procedure. Such an update requires for each vertex $i$ information on the adjacent simplices and vertices, respectively. On a general triangulation, the number of adjacent simplices may be different for each vertex, resulting in heterogenous data structures. such data cannot be processed with JAX. Therefore, we evaluate the maximum number of adjacent simplices $n_{\text{max}}$ of any vertices in the triangulation, and build up the global array with that size. Superfluous entries are padded with a value of `-1`. For every vertex $i$, we then get an array of shape $n_{\text{max}} \times 4$, where the four entries in the last dimension contain (for non-padded data) the index $j$ of an adjacent simplex, as well as the indices of the vertices composing that triangle. This includes, for convenience, the vertex $i$ itself. 

The preprocessing is performed automatically during the initialization of the  [`MeshData`][eikonax.preprocessing.MeshData] object to be used by the solver,
```py
mesh_data = preprocessing.MeshData(vertices, simplices)
```

For a well-defined solution of the eikonal equation, we further require a set of initial sites $\Gamma\subset\Omega$, for which the solution values are known. In Eikonax, an initial site has to be set in the [`InitialSites`][eikonax.preprocessing.InitialSites] object through the index of the respective mesh vertex. Here, we choose $i = 0$ and $u_0 = 0$,
```py
initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
```

Lastly, we set up the configuration for the Eikonax solver via the [`SolverData`][eikonax.solver.SolverData] object:
```py
solver_data = solver.SolverData(
    tolerance=1e-8,
    max_num_iterations=1000,
    loop_type="jitted_while",
    max_value=1000,
    update_rule=corefunctions.HardUpdateRule(),
)
```

The above data class requires some further elaboration, which we give in the following:

- **`tolerance`** is the absolute difference in supremum norm $||\mathbf{u}^{(k+1)} - \mathbf{u}^{(k)}||$ of two solution vector iterates, according to the global update procedure $\mathbf{u}^{(k+1)} = \mathbf{G}(\mathbf{u}^{(k)})$. For tolerance-based solvers, the iteration terminates when this tolerance is undercut.
- **`max_num_iterations`** indicates the maximum number of iterations after which a solver is terminated, regardless of a reached tolerance.
- **`loop_type`** determines the outer loop procedure. Currently implemented options are:
    1. `jitted_for`: JIT-compiles with JAX, runs a fixed number of iterations prescribed through `max_num_iterations`
    2. `jitted_while`: JIT-compiles with JAX, runs until `tolerance` is reached or maximum number of iterations has been performed.
    3. `nonjitted_while`: Like `jitted_while`, but not JIT-compiled with JAX
   
        !!! warning
            Non-jitted loops are very slow, and should only be used for small, exploratory runs. On the other hand, a [Logger][eikonax.logging.Logger] can be passed to the solver for additional output.

- **`max_value`** is the value to which all vertices not belonging to the initial active set $\Gamma$ are initialized. For the algorithm to be well defined, this value needs to be larger than any value of the actual solution.
- **`update_rule`** determines how the update parameters $\lambda$ are restricted to the feasible interval $[0, 1]$. Two rules are available:
    1. [`HardUpdateRule`][eikonax.corefunctions.HardUpdateRule]: infeasible parameters are discarded. The update is continuous, but its derivative jumps where a parameter becomes infeasible.
    2. [`SoftUpdateRule`][eikonax.corefunctions.SoftUpdateRule]`(order, cutoff)`: parameters are mapped smoothly to $[0, 1]$ by [`compute_softminmax`][eikonax.corefunctions.compute_softminmax] with order $\kappa$ (`order`). Parameters further than `cutoff` away from $[0, 1]$ are discarded. This makes the update continuously differentiable, at the price of a bias that decreases with the order.

    !!! info
        The same update rule has to be used for the [`PartialDerivator`][eikonax.derivator.PartialDerivator] when computing derivatives of the solution. The solver provides it through [`Solver.update_rule`][eikonax.solver.Solver.update_rule].

## Initialization and Run
We can now initialize the Eikonax [`Solver`][eikonax.solver.Solver] object and invoke its [`run`][eikonax.solver.Solver.run] method,
```py
eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
solution = eikonax_solver.run(tensor_field)
```

A successful solver run returns a [`Solution`][eikonax.solver.Solution] data class, which contains the actual solution array, the number of performed iterations, and the reached tolerance. In our example, the solution of the eikonal equation looks like this:

<figure markdown="span">
  ![Solution](../images/ug_solve_solution.png){ width="700" }
</figure>

We can clearly observe a circular propagation in the regions of constant conductivity, as well as a "dent" for the regions of slower conductivity.
