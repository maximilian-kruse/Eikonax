"""Test mesh creation and preparation for Eikonax solver runs.

.. admonition:: Info

    The creation of test meshes can be done with any other tool. The format of the required
    adjacency data for Eikonax is strict, however.
"""

from collections.abc import Sequence
from numbers import Integral, Real
from typing import Annotated

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from beartype.vale import Is
from jaxtyping import Float as jtFloat
from jaxtyping import Int as jtInt
from scipy.spatial import Delaunay


# ==================================================================================================
class MeshData(eqx.Module):
    """Data characterizing a computational mesh from a vertex-centered perspective.

    Attributes:
        vertices (jax.Array | npt.NDArray): The coordinates of the vertices in the mesh.
            The dimension of this array is `(num_vertices, dim)`, where num_vertices is the number
            of vertices in the mesh and dim is the dimension of the space in which the mesh is
            embedded.
        simplices (jax.Array | npt.NDArray): The vertex indices for each simplex in the mesh.
            The dimension of this array is `(num_simplices, 3)`, where num_simplices is the number
            of simplices in the mesh.
        adjacency_data (jax.Array | npt.NDArray): Adjacency data of the mesh in flat form. Every
            row corresponds to one pair of a vertex and an adjacent triangle, and contains the
            vertex, the two other vertices of the triangle, and the triangle index. The dimension
            of this array is `(num_incidences, 4)`, with three incidences per triangle. Rows are
            sorted by the (first) vertex index.
        tangent_plane_bases (jax.Array): Orthonormal basis of the plane of every simplex, spanned
            by its edge vectors. The dimension of this array is `(num_simplices, dim, 2)`. The
            update stencil only evaluates the metric on this plane.
        num_vertices (int): Number of vertices in the mesh.
        num_simplices (int): Number of simplices in the mesh.
    """

    vertices: jax.Array
    simplices: jax.Array
    adjacency_data: jax.Array
    tangent_plane_bases: jax.Array
    num_vertices: int
    num_simplices: int

    def __init__(
        self,
        vertices: jtFloat[jax.Array | npt.NDArray, "num_vertices dim"],
        simplices: jtInt[jax.Array | npt.NDArray, "num_simplices 3"],
    ) -> None:
        """Compute adjacency data and tangent plane bases and convert to JAX arrays.

        Args:
            vertices (jax.Array | npt.NDArray): Vertex coordinates
            simplices (jax.Array | npt.NDArray): Vertex indices of all simplices
        """
        self.num_vertices = vertices.shape[0]
        self.num_simplices = simplices.shape[0]
        self.adjacency_data = get_adjacency_data(simplices, self.num_vertices)
        self.vertices = jnp.array(vertices, dtype=jnp.float32)
        self.simplices = jnp.array(simplices, dtype=jnp.int32)
        self.tangent_plane_bases = jnp.array(
            get_tangent_plane_bases(np.asarray(vertices), np.asarray(simplices)), dtype=jnp.float32
        )


class InitialSites(eqx.Module):
    """Initial site info.

    For a unique solution of the state-constrained Eikonal equation, the solution values need to be
    given a number of initial points (at least one). Multiple initial sites need to be compatible,
    in the sense that the arrival time from another source is not smaller than the initial value
    itself. Otherwise, the site is lowered by the wave of the other source, as the solution is the
    minimum over all sources. The derivatives account for this.

    Attributes:
        inds (jax.Array | npt.NDArray): The indices of the nodes where the initial sites are placed.
        values (jax.Array | npt.NDArray): The values of the initial sites.
    """

    inds: jax.Array
    values: jax.Array

    def __init__(
        self,
        inds: jtInt[jax.Array | npt.NDArray, "num_initial_sites"] | Sequence[Integral],
        values: jtFloat[jax.Array | npt.NDArray, "num_initial_sites"] | Sequence[Real],
    ) -> None:
        """Convert to jax arrays.

        Args:
            inds (jax.Array | npt.NDArray | Sequence[int]): Vertex indices of the initial sites
            values (jax.Array | npt.NDArray | Sequence[float]): Values at the initial sites

        Raises:
            ValueError: If there is no initial site, or if a vertex index appears more than once.
        """
        self.inds = jnp.array(inds, dtype=jnp.int32)
        self.values = jnp.array(values, dtype=jnp.float32)
        if self.inds.size == 0:
            raise ValueError("At least one initial site is required.")
        if np.unique(np.asarray(self.inds)).size != self.inds.size:
            raise ValueError("Initial site indices need to be unique.")


# ==================================================================================================
def get_tangent_plane_bases(
    vertices: jtFloat[npt.NDArray, "num_vertices dim"],
    simplices: jtInt[npt.NDArray, "num_simplices 3"],
) -> jtFloat[npt.NDArray, "num_simplices dim 2"]:
    """Orthonormal basis of the plane of every triangle, in double precision.

    The basis is the Q factor of the QR decomposition of the two edge vectors at the first vertex.
    It is orthonormal, so quantities restricted to it do not depend on the shape of the triangle.

    Args:
        vertices (npt.NDArray): Vertex coordinates
        simplices (npt.NDArray): Vertex indices of all triangles

    Returns:
        npt.NDArray: The two basis vectors of every triangle as columns.
    """
    corners = np.asarray(vertices, dtype=np.float64)[simplices]
    edge_matrices = np.stack(
        [corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=-1
    )
    return np.linalg.qr(edge_matrices)[0]


# ==================================================================================================
def create_test_mesh(
    mesh_bounds_x: Annotated[Sequence[Real] | npt.NDArray, Is[lambda x: len(x) == 2]],  # noqa: PLR2004
    mesh_bounds_y: Annotated[Sequence[Real] | npt.NDArray, Is[lambda x: len(x) == 2]],  # noqa: PLR2004
    num_points_x: Annotated[int, Is[lambda x: x >= 2]],  # noqa: PLR2004
    num_points_y: Annotated[int, Is[lambda x: x >= 2]],  # noqa: PLR2004
) -> tuple[jtFloat[npt.NDArray, "num_vertices dim"], jtInt[npt.NDArray, "num_simplices 3"]]:
    """Create a simple test mesh with Scipy's Delaunay functionality.

    This function creates a simple square mesh with Scipy's
    `Delaunay <https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Delaunay.html>`__
    triangulation.

    Args:
        mesh_bounds_x (Sequence[Real] | npt.NDArray): Lower and upper mesh bound for
            x-direction, exactly two values
        mesh_bounds_y (Sequence[Real] | npt.NDArray): Lower and upper mesh bound for
            y-direction, exactly two values
        num_points_x (int): Number of vertices for x-direction, at least two
        num_points_y (int): Number of vertices for y-direction, at least two

    Raises:
        ValueError: If a lower mesh bound is not less than the upper bound. Arguments with the
            wrong number of bounds or fewer than two points are rejected by the type checker.

    Returns:
        tuple[npt.NDArray, npt.NDArray]: Array of vertex coordinates and array of simplex indices
    """
    for mesh_bounds in (mesh_bounds_x, mesh_bounds_y):
        if mesh_bounds[0] >= mesh_bounds[1]:
            raise ValueError(
                f"Lower domain bound ({mesh_bounds[0]}) must be less than upper bound"
                f"({mesh_bounds[1]})"
            )
    mesh_points_x = np.linspace(*mesh_bounds_x, num_points_x)
    mesh_points_y = np.linspace(*mesh_bounds_y, num_points_y)
    mesh_points = np.column_stack(
        (np.repeat(mesh_points_x, num_points_y), np.tile(mesh_points_y, num_points_x))
    )
    triangulation = Delaunay(mesh_points)
    return triangulation.points, triangulation.simplices


# --------------------------------------------------------------------------------------------------
def get_adjacency_data(
    simplices: jtInt[jax.Array | npt.NDArray, "num_simplices 3"],
    num_vertices: Annotated[int, Is[lambda x: x > 0]],
) -> jtInt[jax.Array, "num_incidences 4"]:
    """Preprocess mesh data for a vertex-centered evaluation.

    Standard mesh tools provide vertex coordinates and the vertex indices for each simplex.
    For the vertex-centered solution of the Eikonal equation, however, we need the adjacent
    simplices/vertices for each vertex. This method performs the necessary transformation.

    The result is a flat list of incidences, i.e., of all pairs of a vertex and an adjacent
    triangle. This avoids padding for vertices with fewer adjacent simplices than the maximum
    in the mesh. Per-vertex quantities are obtained from this data with segment operations over the
    first column.

    Args:
        simplices (npt.NDArray): Vertex indices for all simplices
        num_vertices (int): Number of vertices in  the mesh

    Raises:
        ValueError: If simplices reference vertices outside of `[0, num_vertices - 1]`

    Returns:
        npt.NDArray: Array with one row per incidence of vertex and triangle. The dimension is
        `(num_incidences, 4)`, the four entries contain the vertex itself, the two other
        vertices of the triangle, and the triangle index. Rows are sorted by vertex, and by
        triangle index for each vertex.
    """
    simplices = np.asarray(simplices)
    if simplices.min() < 0 or simplices.max() >= num_vertices:
        raise ValueError(f"Simplices need to reference vertices in [0, {num_vertices - 1}].")
    num_simplices = simplices.shape[0]
    node_permutations = ((0, 1, 2), (1, 0, 2), (2, 0, 1))
    simplex_inds = np.arange(num_simplices)
    # Shape (num_simplices, 3, 4): for each simplex, one row per vertex as the center vertex
    incidences = np.stack(
        [
            np.column_stack((simplices[:, list(permutation)], simplex_inds))
            for permutation in node_permutations
        ],
        axis=1,
    ).reshape(-1, 4)
    # A vertex occurs at most once per simplex, so a stable sort orders by simplex index as well
    incidences = incidences[np.argsort(incidences[:, 0], kind="stable")]
    return jnp.array(incidences, dtype=jnp.int32)
