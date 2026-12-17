"""Reusable GeoDataFrame -> Folium maps for notebooks and desktop GUIs.

Folium is optional: install kalden[maps]. No data is uploaded by the exporter.
The resulting HTML embeds selected feature data; standard browser resources and
basemap tiles are remote. Do not distribute sensitive attributes or geometry.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
import math
import os
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import force_2d, get_coordinates, is_missing, is_empty

if TYPE_CHECKING:
    import folium

__all__ = ["MapStyle", "MapLayer", "build_folium_map", "export_folium_map"]


_SHAPES = ("circle", "square", "triangle", "diamond")
_DASHES = {"solid": None, "dashed": "8 6", "dotted": "1 5"}
_GEOMETRIES = {"Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon"}
_COLOR = re.compile(r"(?:#[0-9a-fA-F]{3}|#[0-9a-fA-F]{4}|#[0-9a-fA-F]{6}|#[0-9a-fA-F]{8}|[a-zA-Z]+)\Z")


def _number(name: str, value: float, *, minimum: float, maximum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number.")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")


@dataclass(frozen=True)
class MapStyle:
    """One simple symbol per layer. All sizes and stroke widths are in pixels.

    Point shape: circle, square, triangle, diamond.
    Color: CSS named colors or hex (e.g. '#be123c'). fill_color=None
    inherits color. Set fill_opacity=0 or weight=0 to disable fill/stroke.
    Line styles: solid, dashed, dotted; dash_array overrides the preset.
    The same stroke options apply to polygon outlines and point edges.
    """

    point_shape: str = "circle"
    point_size: float = 12
    color: str = "#2563a8"
    fill_color: str | None = None
    weight: float = 2
    opacity: float = 1.0
    fill_opacity: float = 0.45
    line_style: str = "solid"
    dash_array: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.point_shape not in _SHAPES:
            raise ValueError(f"point_shape must be one of {_SHAPES}.")
        if self.line_style not in _DASHES:
            raise ValueError(f"line_style must be one of {tuple(_DASHES)}.")
        for name, value in (("color", self.color), ("fill_color", self.fill_color)):
            if name == "fill_color" and value is None:
                continue
            if not isinstance(value, str) or not _COLOR.fullmatch(value):
                raise ValueError(f"{name} must be a CSS named or hexadecimal color.")
        _number("point_size", self.point_size, minimum=1, maximum=200)
        _number("weight", self.weight, minimum=0, maximum=100)
        _number("opacity", self.opacity, minimum=0, maximum=1)
        _number("fill_opacity", self.fill_opacity, minimum=0, maximum=1)
        if self.dash_array is not None:
            if isinstance(self.dash_array, (str, bytes)) or not self.dash_array:
                raise ValueError("dash_array must contain positive pixel lengths.")
            for dash in self.dash_array:
                _number("dash_array entry", dash, minimum=0.01, maximum=1000)
            object.__setattr__(self, "dash_array", tuple(self.dash_array))

    def _dash(self) -> str | None:
        if self.dash_array is not None:
            return " ".join(str(float(entry)) for entry in self.dash_array)
        return _DASHES[self.line_style]

    def _path_options(self, geometry_type: str) -> dict:
        fill = not geometry_type.endswith("LineString") and self.fill_opacity > 0
        options = {
            "color": self.color, "weight": float(self.weight),
            "opacity": float(self.opacity), "stroke": self.weight > 0,
            "fill": fill, "fillColor": self.fill_color or self.color,
            "fillOpacity": float(self.fill_opacity) if fill else 0.0,
        }
        if self._dash() is not None:
            options["dashArray"] = self._dash()
        return options


@dataclass(frozen=True)
class MapLayer:
    """GeoDataFrame with optional display settings.

    Only tooltip_fields and popup_fields are embedded as feature attributes.
    Fields are rendered as escaped text, not HTML. Use distinct layer names
    in the input mapping; use show=False for initially hidden overlays.
    """

    gdf: gpd.GeoDataFrame
    style: MapStyle = field(default_factory=MapStyle)
    tooltip_fields: Sequence[str] = ()
    popup_fields: Sequence[str] = ()
    show: bool = True


def _folium():
    try:
        import folium
    except ImportError as exc:
        raise ImportError("Folium maps require the optional kalden[maps] dependencies.") from exc
    return folium


def _point_marker(folium, style: MapStyle):
    if style.point_shape == "circle":
        # Leaflet Canvas can render large numbers of vector circles efficiently.
        return folium.CircleMarker(radius=float(style.point_size) / 2,
                                   **style._path_options("Point"))

    # One static lightweight DivIcon per layer, attached via GeoJSON pointToLayer.
    # SVG has a genuine independent edge/fill even on triangles and diamonds.
    size, width = float(style.point_size), float(style.weight)
    pad = width + 1
    end, center = pad + size, pad + size / 2
    extent = math.ceil(size + 2 * pad)
    if style.point_shape == "square":
        points = [(pad, pad), (end, pad), (end, end), (pad, end)]
    elif style.point_shape == "triangle":
        points = [(center, pad), (end, end), (pad, end)]
    else:
        points = [(center, pad), (end, center), (center, end), (pad, center)]
    points_text = " ".join(f"{x},{y}" for x, y in points)
    dash = "" if style._dash() is None else f' stroke-dasharray="{style._dash()}"'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{extent}" height="{extent}" '
        f'viewBox="0 0 {extent} {extent}">'
        f'<polygon points="{points_text}" fill="{style.fill_color or style.color}" '
        f'fill-opacity="{float(style.fill_opacity)}" stroke="{style.color}" '
        f'stroke-width="{width}" stroke-opacity="{float(style.opacity)}" '
        f'stroke-linejoin="round"{dash}/></svg>'
    )
    return folium.Marker(icon=folium.DivIcon(
        html=svg, icon_size=(extent, extent), icon_anchor=(center, center),
        class_name="kalden-map-marker",
    ))


def _field_list(layer: MapLayer, fields: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(fields, (str, bytes)):
        raise TypeError(f"{name}: pass field names as a sequence, not a string.")
    result = tuple(fields)
    if any(not isinstance(col, str) for col in result):
        raise TypeError(f"{name}: field names must be strings.")
    if len(set(result)) != len(result):
        raise ValueError(f"{name}: duplicate field names.")
    invalid = set(result) - set(layer.gdf.columns)
    invalid.update(col for col in result if col in layer.gdf.columns
                   and (col == layer.gdf.geometry.name or isinstance(layer.gdf[col], gpd.GeoSeries)))
    if invalid:
        raise ValueError(f"{name}: unknown or geometry fields: {sorted(invalid)}.")
    return result


def _display_value(value):
    # Folium builds tooltip/popup HTML with innerHTML. Escape model text.
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return escape(str(value), quote=True)


def _prepare_layer(layer: MapLayer, name: str):
    gdf = layer.gdf
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"{name}: expected a GeoDataFrame.")
    if not gdf.columns.is_unique:
        raise ValueError(f"{name}: duplicate GeoDataFrame columns.")
    if not isinstance(layer.style, MapStyle):
        raise TypeError(f"{name}: style must be MapStyle.")
    if not isinstance(layer.show, bool):
        raise TypeError(f"{name}: show must be a Boolean.")
    try:
        geometry = gdf.geometry
    except AttributeError as exc:
        raise ValueError(f"{name}: no active geometry column.") from exc

    tooltip = _field_list(layer, layer.tooltip_fields, f"{name} tooltip_fields")
    popup = _field_list(layer, layer.popup_fields, f"{name} popup_fields")
    fields = tuple(dict.fromkeys(tooltip + popup))
    keys = {col: f"field_{i}" for i, col in enumerate(fields)}
    located = ~is_missing(geometry.array) & ~is_empty(geometry.array)
    skipped = int((~located).sum())
    if skipped:
        warnings.warn(f"{name}: skipped {skipped} missing/empty geometries.", stacklevel=3)
    if not located.any():
        return None, None, tooltip, popup, keys
    if gdf.crs is None:
        raise ValueError(f"{name}: define the input CRS before exporting.")
    # Drop Z (2D display), transform a copy, no CRS guessing or source mutation.
    visible = gdf.loc[located]
    geo = visible.geometry.to_crs("EPSG:4326")
    kinds = set(geo.geom_type)
    if kinds - _GEOMETRIES:
        raise ValueError(f"{name}: unsupported geometry types {sorted(kinds - _GEOMETRIES)}.")
    coords = get_coordinates(geo.to_numpy())
    if (not np.isfinite(coords).all() or (np.abs(coords[:, 0]) > 180).any()
            or (np.abs(coords[:, 1]) > 90).any()):
        raise ValueError(f"{name}: invalid longitude/latitude after reprojection; check source CRS.")
    display = gpd.GeoDataFrame(
        {keys[col]: visible[col].map(_display_value).to_numpy() for col in fields},
        geometry=gpd.GeoSeries(force_2d(geo.to_numpy()), crs="EPSG:4326"),
    )
    # GeoJSON feature properties contain only explicitly selected fields.
    # A new RangeIndex supplies stable unique feature IDs even for duplicate source indices.
    data = display.to_geo_dict(na="null", show_bbox=False, drop_id=False)
    return data, display.total_bounds, tooltip, popup, keys


def build_folium_map(
    layers: Mapping[str, gpd.GeoDataFrame | MapLayer],
    *,
    title: str | None = None,
    tiles: str | None = "OpenStreetMap",
    tile_attribution: str | None = None,
    location: tuple[float, float] | None = None,
    zoom_start: int = 12,
    fit_bounds: bool = True,
    max_fit_zoom: int = 17,
    layer_control: bool = True,
    prefer_canvas: bool = True,
) -> folium.Map:
    """Create a Folium Map from named layers in drawing order.

    Each mapping value is a GeoDataFrame or MapLayer with explicit symbology.
    Accepts points, lines, polygons and their multi-geometries (also mixed
    layers). All non-empty layers must have a defined CRS. None/empty feature
    geometries are omitted with a warning; empty layers remain in LayerControl.
    The input frames are not modified. Underlying data is embedded in the HTML.

    By default the map fits the combined extent of drawable layers, including
    initially hidden layers. Set fit_bounds=False to use location/zoom_start
    (location uses latitude, longitude). When no geometry or location is
    available, the map opens at world scale. Set tiles=None for no basemap.
    A custom tile URL requires tile_attribution; tile provider/URL is trusted
    configuration, not a model attribute.

    Return a Folium Map for further customization or .save().
    """
    folium = _folium()
    if not isinstance(layers, Mapping):
        raise TypeError("layers must be a mapping of names to GeoDataFrames or MapLayer objects.")
    if not layers:
        raise ValueError("Provide at least one named map layer.")
    _number("zoom_start", zoom_start, minimum=0, maximum=22)
    _number("max_fit_zoom", max_fit_zoom, minimum=0, maximum=22)
    if location is not None:
        if len(location) != 2:
            raise ValueError("location must be (latitude, longitude).")
        _number("latitude", location[0], minimum=-90, maximum=90)
        _number("longitude", location[1], minimum=-180, maximum=180)

    prepared = []
    bounds = []
    for name, value in layers.items():
        if not isinstance(name, str) or not name.strip() or name == "__proto__":
            raise ValueError("Layer names must be nonblank strings (not __proto__).")
        layer = value if isinstance(value, MapLayer) else MapLayer(value)
        data, extent, tooltip, popup, keys = _prepare_layer(layer, name)
        prepared.append((name, layer, data, tooltip, popup, keys))
        if extent is not None:
            bounds.append(extent)

    if bounds:
        extents = np.asarray(bounds)
        xmin, ymin = extents[:, :2].min(axis=0)
        xmax, ymax = extents[:, 2:].max(axis=0)
        combined = [[float(ymin), float(xmin)], [float(ymax), float(xmax)]]
        center = [(ymin + ymax) / 2, (xmin + xmax) / 2]
    else:
        combined = None
        center = [0.0, 0.0]
    start_location = list(location) if location is not None else center
    start_zoom = int(zoom_start) if bounds or location is not None else 2
    result = folium.Map(
        location=start_location,
        zoom_start=start_zoom,
        tiles=None,
        control_scale=True,
        prefer_canvas=prefer_canvas,
    )

    if tiles is not None:
        folium.TileLayer(
            tiles=tiles,
            attr=tile_attribution,
            name="Basemap",
            overlay=True,
            control=True,
            show=True,
        ).add_to(result)
        
    if title is not None:
        result.get_root().title = escape(str(title), quote=True)
    for name, layer, data, tooltip, popup, keys in prepared:
        # A FeatureGroup keeps every selected layer toggleable, even with no issues.
        group = folium.FeatureGroup(name=escape(name, quote=True), show=layer.show).add_to(result)
        if data is None:
            continue
        style = layer.style
        ftooltip = (folium.GeoJsonTooltip(fields=[keys[col] for col in tooltip],
                                           aliases=[escape(col, quote=True) for col in tooltip])
                    if tooltip else None)
        fpopup = (folium.GeoJsonPopup(fields=[keys[col] for col in popup],
                                       aliases=[escape(col, quote=True) for col in popup])
                  if popup else None)
        folium.GeoJson(
            data, embed=True, control=False,
            marker=_point_marker(folium, style),
            style_function=lambda feature, s=style: s._path_options(feature["geometry"]["type"]),
            tooltip=ftooltip, popup=fpopup,
        ).add_to(group)

    if fit_bounds and combined is not None:
        result.fit_bounds(combined, padding=(20, 20), max_zoom=int(max_fit_zoom))
    if layer_control:
        folium.LayerControl(collapsed=False).add_to(result)
    return result


def export_folium_map(
    layers: Mapping[str, gpd.GeoDataFrame | MapLayer],
    export_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    **map_options,
) -> Path:
    """Write a single multilayer HTML file. Return its path, raise on failure.

    map_options are forwarded to build_folium_map. The complete HTML is
    rendered into a staging file before the destination is published.
    Existing files are preserved unless overwrite=True.
    """
    path = Path(export_path)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Expected an .html or .htm output path.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}.")
    result = build_folium_map(layers, **map_options)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".kalden_map_", dir=path.parent) as temp:
        staged = Path(temp) / "map.html"
        result.save(str(staged))
        if overwrite:
            os.replace(staged, path)
        else:
            # Reserve exclusively; another process may have created the target.
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            try:
                os.replace(staged, path)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    return path
