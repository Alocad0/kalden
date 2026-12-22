# Spatial — `kalden.core.spatial`

Helpers for reading and exporting vector data, styling GeoPackages for QGIS,
extracting geometries from CAD drawings, and producing interactive maps.

## Modules

| Module | Main API | Purpose |
| --- | --- | --- |
| [`io.py`](io.py) | `read_spatial_file()`, `export_gdf()` | Read shapefiles and GeoPackages; list layers and write spatial data |
| [`io.py`](io.py) | `list_builtin_qml_styles()`, `insert_qml_style_into_gpkg()` | Discover bundled QML styles and store them in a GeoPackage |
| [`cad.py`](cad.py) | `CADFile`, `cad_to_geopackage()` | Unified DXF/DWG extraction, styling and layered GIS export |
| [`dxf.py`](dxf.py) | `DXFFile` | Earlier DXF-specific reader, retained for existing workflows |
| [`maps.py`](maps.py) | `MapStyle`, `MapLayer`, `build_folium_map()`, `export_folium_map()` | Interactive, multilayer Folium maps in notebooks or standalone HTML |

## Spatial I/O and QGIS styles

```python
from kalden.core.spatial.io import (
    list_spatial_layers, read_spatial_file, export_gdf,
    list_builtin_qml_styles, insert_qml_style_into_gpkg,
)

print(list_spatial_layers("network.gpkg"))
nodes = read_spatial_file("network.gpkg", layer="nodes", target_crs=2056)
ok = export_gdf(nodes, "output/network.gpkg", layer_name="nodes")
if ok:
    print(list_builtin_qml_styles(print_styles=False))
    insert_qml_style_into_gpkg(
        "output/network.gpkg", "nodes", builtin_style="mike_plus_nodes",
    )
```

- Provide a layer name for a GeoPackage with several layers; the single layer
  can be inferred when it is the only one.
- The input must have a known CRS. `target_crs` reprojects coordinates rather
  than merely attaching new CRS metadata.
- `export_gdf()` returns a success flag, refuses empty frames, and does not
  overwrite existing layers by default. GeoPackage layer replacement uses a
  temporary copy. Shapefile exports use `export_file_type="shp"`.
- A QML style may be supplied by path or by name from [bundled styles](../../styles/),
  not both. The style is inserted into the GeoPackage's QGIS layer-styles
  table; it does not alter feature geometries.
- Style templates assume particular layer fields and geometry types. Check
  their suitability before applying them.

## DXF and DWG → GIS

DXF works with the standard `ezdxf` dependency. DWG support requires an
approved installation of the optional native `dwgtodxf` package.

```bash
python -m pip install dwgtodxf
```

Prefer the unified CAD interface for new workflows:

```python
from kalden.core.spatial.cad import CADFile, cad_to_geopackage

drawing = CADFile("drawing.dxf", crs="EPSG:2056")
drawing.describe()
drawing.extract_features()
layers = drawing.to_geodataframes()

# Convenience workflow for a DWG or DXF file:
cad_to_geopackage(
    "drawing.dwg", "output/drawing.gpkg", crs="EPSG:2056",
    apply_style=True,
)
```

CAD extraction separates supported entity types into GeoDataFrames, exposes
diagnostics and can export mixed spatial geometry families as separate layers.
It can expand blocks and approximate curves using configurable settings.
The supplied CRS must describe the actual CAD coordinates; it is not a
georeferencing solution. Validate geometry, units, text, colors and line
appearance in the target GIS.

**Overwrite caution:** `CADFile.to_geopackage(overwrite=True)` replaces the
entire destination GeoPackage, unlike the layer-specific overwrite behavior
of `io.export_gdf()`.

## Interactive multilayer maps

Install mapping dependencies first:

```bash
python -m pip install ".[maps]"
```

```python
from kalden.core.spatial.maps import MapLayer, MapStyle, export_folium_map
from kalden.core.spatial.io import read_spatial_file

nodes = read_spatial_file("network.gpkg", layer="nodes")
links = read_spatial_file("network.gpkg", layer="links")

export_folium_map(
    {
        "Nodes": MapLayer(nodes, style=MapStyle(color="#e76f51", point_size=10)),
        "Links": MapLayer(links, style=MapStyle(color="#2563a8", weight=2)),
    },
    "output/network.html",
    title="Network inspection",
    tiles="OpenStreetMap",
)
```

Use `build_folium_map()` to obtain a map object for Jupyter instead of saving
HTML. Layers can be toggled in the layer control; styles, tooltip/popup fields
and initial visibility can be configured per layer. Use `tiles=None` to omit
the default basemap. Web tile layers normally require internet access.

For interactive thematic inspection of a single GeoDataFrame, see the
[GeoDataFrameViewer](../datascience/README.md#view-a-geodataframe).

[Back to core](../README.md) · [Back to Kalden](../../../../README.md)
