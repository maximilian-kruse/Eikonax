"""Sphinx configuration for the Eikonax documentation."""

import ast
import shutil
from importlib import metadata
from pathlib import Path

from sphinx.application import Sphinx

# -- Project information ---------------------------------------------------------------------------
project = "Eikonax"
author = "Maximilian Kruse"
copyright = "2025, Maximilian Kruse"  # noqa: A001
try:
    release = metadata.version("eikonax")
except metadata.PackageNotFoundError:
    release = "unknown"

# -- General configuration -------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_nb",
]
exclude_patterns = ["_build", "_templates", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
default_role = "code"
nitpicky = True

# Types in docstring fields are free-form: unions, aliases and names relative to the package
nitpick_ignore_regex = [
    ("py:class", r"equinox\._module.*"),
    ("py:class", r".*\|.*"),
    ("py:class", r"(np|npt)\..*|Real|Path"),
    (
        "py:class",
        r"(loops|preprocessing|corefunctions|tensorfield|solver|derivator|linalg|logs|finitediff)\..*",
    ),
]

# -- Markdown pages and notebooks ------------------------------------------------------------------
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
myst_heading_anchors = 3
# The tutorial notebooks are executed by the test suite, the stored outputs are rendered here
nb_execution_mode = "off"

# -- API documentation -----------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False


def _public_functions(package: Path) -> dict[str, list[str]]:
    """List the public top-level functions of each module, found in the source.

    While Sphinx imports a module, Equinox's `filter_jit` functions turn into bound methods whose
    `__module__` is `equinox._jit`. Autosummary then mistakes them for imports and skips them. The
    source tree is not affected by this, so the template merges this list into its own.
    """
    functions = {}
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text())
        names = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        ]
        functions[f"{package.name}.{path.stem}"] = names
    return functions


autosummary_context = {
    "extra_functions": _public_functions(Path(__file__).parents[1] / "src" / "eikonax")
}
# Types are documented in the docstrings, annotations (jaxtyping, beartype) are not rendered
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_class_signature = "separated"

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}
intersphinx_timeout = 10

# -- HTML output -----------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "Eikonax"
html_logo = "images/radio_tower.png"
html_favicon = "images/radio_tower.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "github_url": "https://github.com/maximilian-kruse/Eikonax",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}


# -- Tutorial notebooks ----------------------------------------------------------------------------
def _copy_notebooks(app: Sphinx) -> None:
    """Copy the example notebooks into the source tree.

    The notebooks live in `examples/`. MyST resolves relative links against the real path of a
    document, which breaks for symlinks that point out of the source tree. Copies keep the
    relative links between the notebooks valid in the documentation and in Jupyter alike.
    """
    source = Path(app.confdir).parent / "examples"
    target = Path(app.confdir) / "tutorials"
    target.mkdir(exist_ok=True)
    for notebook in source.glob("*.ipynb"):
        shutil.copy2(notebook, target / notebook.name)


def setup(app: Sphinx) -> None:
    """Register the notebook copy step."""
    app.connect("builder-inited", _copy_notebooks)
