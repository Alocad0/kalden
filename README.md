# Kalden

Kalden is a Python utility library for engineering, time-series analysis and
geospatial workflows, with specialized tools for DHI MIKE and MIKE+ models.

It provides reusable helpers for notebooks, scripts and applications. The
package includes time-series processing, hydraulic-model inspection and QA,
CAD/GIS conversion, interactive maps, and filesystem utilities.

## Installation

Requires Python 3.12 or newer. From the repository root:

```bash
python -m pip install .
```

Install optional extras as needed (for example, several at once):

```bash
python -m pip install ".[maps,widgets]"
```

| Extra | Enables |
| --- | --- |
| `maps` | Interactive Folium/GeoPandas maps |
| `widgets` | Jupyter widgets for MIKE 1D results |
| `plot-export` | Static Plotly image export (Kaleido) |
| `mikeplus` | Optional MIKE+ Python API dependency |
| `dev` | Testing and distribution tools |

DWG extraction additionally requires the optional `dwgtodxf` package; DXF
extraction works with the standard dependencies.

## Modules and documentation

| Area | What it provides |
| --- | --- |
| [Core / filesystem](source/kalden/core/README.md) | Paths, directories, temporary files and encoding detection |
| [Data science](source/kalden/core/datascience/README.md) | pandas time series, numeric validation, discharge-volume integration, GeoDataFrame viewing |
| [MIKE / MIKE+](source/kalden/core/mike/README.md) | DFS0, CSV conversion, RES1D results, scenario-aware model reading, topology, comparisons, QA and change history |
| [Spatial](source/kalden/core/spatial/README.md) | GeoPackages, shapefiles, QGIS styles, CAD/DXF/DWG extraction and multilayer HTML maps |
| [Plotting](source/kalden/misc/plotting.py) | Plotly palettes, filled rectangles, image export and heatmap color scales |

Bundled [QGIS styles](source/kalden/styles/) and [Excel templates](source/kalden/templates/)
are installed with the package. Follow the module-specific guides for examples,
supported formats, units, and limitations.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The test workflow covers Python 3.12 and 3.13. See [pyproject.toml](pyproject.toml)
for the current package version and dependencies, and [LICENSE](LICENSE) for licensing.
