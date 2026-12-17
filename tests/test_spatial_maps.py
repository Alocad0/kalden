"""Tests for the optional Folium maps backend."""
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import (
    GeometryCollection, LineString, MultiLineString, MultiPoint,
    MultiPolygon, Point, Polygon,
)

folium = pytest.importorskip("folium")
from kalden.core.spatial.maps import MapLayer, MapStyle, build_folium_map, export_folium_map


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs=2056)


def overlays(m):
    return {child.layer_name: child for child in m._children.values()
            if isinstance(child, folium.FeatureGroup)}


def geojson(group):
    return next(child for child in group._children.values()
                if isinstance(child, folium.GeoJson))


def test_named_layers_reprojection_and_nonmutation():
    nodes = frame([Point(2600000, 1200000), Point(2600010, 1200005)], MUID=["n1", "n2"])
    pipes = frame([LineString([(2600000, 1200000), (2600010, 1200005)])], MUID=["p1"])
    before = nodes.copy(deep=True)
    m = build_folium_map({
        "Pipes": MapLayer(pipes, MapStyle(color="#3399ff", weight=3, line_style="dashed")),
        "Nodes": MapLayer(nodes, MapStyle(point_size=14), tooltip_fields=["MUID"], show=False),
    }, tiles=None)
    groups = overlays(m)
    assert list(groups) == ["Pipes", "Nodes"]
    assert not groups["Nodes"].show
    points = geojson(groups["Nodes"])
    assert points.data["features"][0]["geometry"]["coordinates"] == pytest.approx((7.4386, 46.9511), abs=0.001)
    assert points.marker.options["radius"] == 7
    lines = geojson(groups["Pipes"])
    assert lines.style_function(lines.data["features"][0])["dashArray"] == "8 6"
    assert not lines.style_function(lines.data["features"][0])["fill"]
    assert any(isinstance(child, folium.FitBounds) for child in m._children.values())
    assert any(isinstance(child, folium.LayerControl) for child in m._children.values())
    assert not any(isinstance(child, folium.TileLayer) for child in m._children.values())
    pd.testing.assert_frame_equal(nodes, before)
    html = m.get_root().render()
    assert "Pipes" in html and "Nodes" in html and "MUID" in html and "n1" in html


@pytest.mark.parametrize("shape", ["circle", "square", "triangle", "diamond"])
def test_point_shapes_and_paint(shape):
    s = MapStyle(point_shape=shape, point_size=18, color="#112233",
                 fill_color="#abcdef", fill_opacity=0.8, opacity=0.6, weight=3,
                 dash_array=(4, 2))
    m = build_folium_map({"Points": MapLayer(frame([Point(2600000, 1200000)]), s)}, tiles=None)
    gj = geojson(overlays(m)["Points"])
    if shape == "circle":
        assert isinstance(gj.marker, folium.CircleMarker)
        assert gj.marker.options["radius"] == 9
        assert gj.marker.options["fillColor"] == "#abcdef"
    else:
        assert isinstance(gj.marker, folium.Marker)
        svg = gj.marker.icon.options["html"]
        assert "<polygon" in svg and 'fill="#abcdef"' in svg and 'stroke="#112233"' in svg
        assert 'stroke-dasharray="4.0 2.0"' in svg
        assert 'fill-opacity="0.8"' in svg and 'stroke-opacity="0.6"' in svg
    assert "pointToLayer" in m.get_root().render()


def test_mixed_geometry_layer_and_no_line_fill():
    a, b, c = (2600000, 1200000), (2600010, 1200010), (2600010, 1200000)
    poly = Polygon([a, b, c, a])
    mixed = frame([Point(a), MultiPoint([a, b]), LineString([a, b]),
                   MultiLineString([[a, b], [b, c]]), poly, MultiPolygon([poly])])
    s = MapStyle(weight=0, fill_opacity=0.75)
    m = build_folium_map({"Mixed": MapLayer(mixed, s)}, tiles=None)
    gj = geojson(overlays(m)["Mixed"])
    features = gj.data["features"]
    assert len(features) == 6
    for f in features:
        opts = gj.style_function(f)
        assert opts["fill"] == (not f["geometry"]["type"].endswith("LineString"))
        assert not opts["stroke"]
    m.get_root().render()


def test_explicit_attributes_escape_html_and_omit_unselected():
    gdf = frame([Point(2600000, 1200000), Point(2600001, 1200001)],
                MUID=["<img src=x onerror=alert(1)>", None],
                notes=["</script><script>alert(42)</script>", pd.Timestamp("2026-12-01")],
                confidential=["SECRET_DO_NOT_EXPORT", "SECRET_DO_NOT_EXPORT"],
                style=["special field", "another"])
    gdf.index = [1, 1]
    layer = MapLayer(gdf, tooltip_fields=["MUID"], popup_fields=["MUID", "notes", "style"])
    m = build_folium_map({"<em>Unsafe label</em>": layer}, tiles=None,
                         title="<script>BAD_TITLE</script>")
    group = overlays(m)["&lt;em&gt;Unsafe label&lt;/em&gt;"]
    gj = geojson(group)
    props = [f["properties"] for f in gj.data["features"]]
    assert props[0]["field_0"] == "&lt;img src=x onerror=alert(1)&gt;"
    assert props[0]["field_1"].startswith("&lt;/script&gt;")
    assert props[1]["field_0"] is None
    assert props[0]["field_2"] == "special field"
    assert len({feature["id"] for feature in gj.data["features"]}) == 2
    rendered = m.get_root().render()
    assert "SECRET_DO_NOT_EXPORT" not in rendered
    assert "<img src=x onerror" not in rendered
    assert "</script><script>alert(42)</script>" not in rendered
    assert "<script>BAD_TITLE</script>" not in rendered
    assert "notes" in rendered and "MUID" in rendered


def test_empty_and_null_layers_preserved():
    empty = gpd.GeoDataFrame(geometry=[], crs=2056)
    missing = frame([None, Point(), Point(2600000, 1200000)], asset_id=["a", "b", "c"])
    with pytest.warns(UserWarning, match="skipped 2"):
        m = build_folium_map({"Clean rule": empty, "Findings": missing}, tiles=None)
    assert list(overlays(m)) == ["Clean rule", "Findings"]
    assert not overlays(m)["Clean rule"]._children
    assert len(geojson(overlays(m)["Findings"]).data["features"]) == 1
    m.get_root().render()
    all_empty = build_folium_map({"Clean": empty}, tiles=None)
    assert all_empty.location == [0, 0]
    assert not any(isinstance(child, folium.FitBounds) for child in all_empty._children.values())


def test_manual_view_and_basemap():
    gdf = frame([Point(2600000, 1200000)])
    m = build_folium_map({"Points": gdf}, location=(46.8, 8.2), zoom_start=9,
                         fit_bounds=False, layer_control=False, tiles="OpenStreetMap")
    assert m.location == [46.8, 8.2]
    assert not any(isinstance(child, (folium.FitBounds, folium.LayerControl)) for child in m._children.values())
    assert any(isinstance(child, folium.TileLayer) for child in m._children.values())
    m.get_root().render()


@pytest.mark.parametrize("kwargs", [
    {"color": 'red" onclick="oops'}, {"point_size": -1},
    {"weight": -2}, {"fill_opacity": 2}, {"opacity": float("nan")},
    {"point_shape": "star"}, {"line_style": "zigzag"}, {"dash_array": (1, 0)},
])
def test_invalid_styles(kwargs):
    with pytest.raises((ValueError, TypeError)):
        MapStyle(**kwargs)


def test_invalid_input_and_fields():
    gdf = frame([Point(2600000, 1200000)], MUID=["n1"])
    with pytest.raises(ValueError, match="unknown or geometry"):
        build_folium_map({"A": MapLayer(gdf, tooltip_fields=["oops"])})
    with pytest.raises(ValueError, match="unknown or geometry"):
        build_folium_map({"A": MapLayer(gdf, popup_fields=["geometry"])})
    with pytest.raises(TypeError, match="sequence"):
        build_folium_map({"A": MapLayer(gdf, tooltip_fields="MUID")})
    with pytest.raises(TypeError, match="GeoDataFrame"):
        build_folium_map({"A": pd.DataFrame({"x": [1]})})
    with pytest.raises(ValueError, match="CRS"):
        build_folium_map({"A": gdf.set_crs(None, allow_override=True)})
    with pytest.raises(ValueError, match="unsupported geometry"):
        build_folium_map({"A": frame([GeometryCollection([Point(2600000, 1200000)])])})
    with pytest.raises(ValueError, match="invalid longitude"):
        build_folium_map({"A": gpd.GeoDataFrame(geometry=[Point(250, 91)], crs=4326)})
    with pytest.raises(ValueError, match="at least one"):
        build_folium_map({})


def test_export_atomic_overwrite(tmp_path, monkeypatch):
    gdf = frame([Point(2600000, 1200000)])
    path = tmp_path / "nested" / "map.html"
    assert export_folium_map({"Nodes": gdf}, path, tiles=None) == path
    prior = path.read_bytes()
    assert b"Nodes" in prior and b"L.geoJson" in prior
    with pytest.raises(FileExistsError):
        export_folium_map({"Other": gdf}, path, tiles=None)
    assert path.read_bytes() == prior
    original_save = folium.Map.save
    def broken_save(*args, **kwargs):
        raise RuntimeError("simulated write problem")
    monkeypatch.setattr(folium.Map, "save", broken_save)
    with pytest.raises(RuntimeError, match="simulated"):
        export_folium_map({"Other": gdf}, path, tiles=None, overwrite=True)
    assert path.read_bytes() == prior
    monkeypatch.setattr(folium.Map, "save", original_save)
    export_folium_map({"Other": gdf}, path, tiles=None, overwrite=True)
    assert b"Other" in path.read_bytes()
    assert not list(path.parent.glob(".kalden_map_*"))
    with pytest.raises(ValueError, match="html"):
        export_folium_map({"Nodes": gdf}, tmp_path / "map.gpkg")
