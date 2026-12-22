# kalden

`kalden` is a small Python utilities package that provides helpers for
filesystem operations, data handling, MIKE workflows, geospatial exports,
and plotting.

## Features

- Simple filesystem helpers for directory creation, cleanup, and temporary directories
- File existence and encoding detection utilities
- Data science helpers for pandas workflows, gap filling, resampling, and time series processing
- Geospatial helpers for reading/writing spatial files, CAD/DXF extraction, and styling QGIS layers
- MIKE-specific utilities for `dfs0`, `res1d`, and MIKE+ workflows
- Plotly figure export, filled rectangles, and color palette utilities

## Installation

Install from source with Python 3.12 or newer:

```bash
python -m pip install .
```

For development dependencies, install:

```bash
python -m pip install .[dev]
```

Optional features:

```bash
python -m pip install .[plot-export]
python -m pip install .[mikeplus]
python -m pip install .[widgets]
python -m pip install .[maps]
```

## Quick Start

```python
from kalden.core.io import hello, create_temp_dir

print(hello("World"))

temp_dir = create_temp_dir()
print(f"Temporary directory created at: {temp_dir}")
```

## Example usage

### File system helpers

```python
from kalden.core.io import ensure_file_dir_exists, empty_dir

ensure_file_dir_exists("output/report.txt")
empty_dir("temp", missing_ok=True)
```

### MIKE dfs0 helpers

```python
from kalden.core.mike.timeseries import Dfs0

reader = Dfs0("path/to/file.dfs0")
dataset = reader.validate_timestamps()
df = reader.to_dataframe()
converted = reader.rewrite("path/to/output.dfs0", overwrite=True)
```

### Export spatial data

```python
import geopandas as gpd
from kalden.core.spatial.io import export_gdf

gdf = gpd.GeoDataFrame(
    {"id": [1]},
    geometry=gpd.points_from_xy([2600000], [1200000]),
    crs="EPSG:2056",
)
export_gdf(gdf, "output/layers.gpkg", layer_name="my_layer", overwrite=True)
```

## Project Structure

- `source/kalden/`
  - `core/` — core utilities and IO helpers
  - `core/datascience/` — pandas and generic data helpers
  - `core/spatial/` — geospatial IO and QGIS style helpers
  - `core/mike/` — MIKE format and time series conversion utilities
  - `misc/` — plotting utilities
  - `styles/` — bundled QML styles
  - `templates/` — package templates

## Tests

The repository uses `pytest` for unit tests. Run the test suite with:

```bash
python -m pytest
```

## License

This project is released under the terms of the `LICENSE` file.

