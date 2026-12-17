"""Read-only, scenario-aware quality checks for MIKE+ collection systems.

Use validate_topology() for an existing MPlusTopology, or validate_model()
for a MPlusModel or a .sqlite/.mupp path. No model database is written.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd
    from .mike_plus import MPlusModel, MPlusTopology

NODE_LEVEL = "NODE_001"
PIPE_SLOPE = "PIPE_001"
RULES = {NODE_LEVEL: ("nodes", "Ground level > invert level"),
         PIPE_SLOPE: ("links", "Pipe slope > 0")}
STATUSES = ("PASS", "FAIL", "NOT_EVALUATED", "SKIPPED")
CHECK_COLUMNS = (
    "scenario", "rule_id", "layer", "asset_id", "status", "message",
    "value", "unit", "ground_level_m", "invert_level_m",
    "from_node_id", "to_node_id", "up_level_m", "down_level_m", "length_m",
    "up_level_source", "down_level_source", "length_source",
)


@dataclass
class MPlusQAReport:
    """One check record per asset/rule, including passes and unchecked assets."""

    scenario: str
    checks: pd.DataFrame
    spatial: dict[str, gpd.GeoDataFrame]

    @property
    def issues(self) -> pd.DataFrame:
        """Failed checks and checks for which required data was invalid/missing."""
        return self.checks.loc[
            self.checks["status"].isin(("FAIL", "NOT_EVALUATED"))
        ].copy()

    @property
    def summary(self) -> pd.DataFrame:
        """One row per rule, even if the input layer was empty."""
        rows = []
        for rule_id, (layer, description) in RULES.items():
            counts = self.checks.loc[self.checks.rule_id == rule_id, "status"].value_counts()
            rows.append({"scenario": self.scenario, "rule_id": rule_id,
                         "layer": layer, "description": description,
                         "total": int(counts.sum()),
                         **{status.lower(): int(counts.get(status, 0)) for status in STATUSES}})
        return pd.DataFrame(rows)

    @property
    def passed(self) -> bool:
        """True only if each rule evaluated at least one asset, with no issues.

        Explicitly skipped assets do not fail the report; they remain visible
        in the checks table and summary. Empty inputs are not a successful QA.
        """
        return self.issues.empty and bool((self.summary["pass"] > 0).all())

    def for_layer(self, layer: str) -> pd.DataFrame:
        """Return the issues for nodes or links."""
        if layer not in ("nodes", "links"):
            raise ValueError("Expected layer 'nodes' or 'links'.")
        return self.issues.loc[lambda frame: frame.layer == layer].copy()

    def to_csv(self, directory: str | PathLike[str]) -> None:
        """Write summary.csv, checks.csv and issues.csv (UTF-8 with BOM)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, table in (("summary", self.summary), ("checks", self.checks),
                            ("issues", self.issues)):
            table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")

    def to_geopackage(self, path: str | PathLike[str]) -> list[str]:
        """Export located issues as QA node/link layers for QGIS.

        Passes/skips and issues without geometry remain in the CSV report.
        Existing files are refused; no file is made if nothing can be mapped.
        """
        path = Path(path)
        if path.suffix.lower() != ".gpkg":
            raise ValueError("Expected a .gpkg output path.")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        layers = {}
        for layer, frame in self.spatial.items():
            located = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
            if not located.empty:
                if located.crs is None:
                    raise ValueError(f"{layer} has no defined CRS; cannot export safely.")
                layers[f"qa_{layer}"] = located
        if not layers:
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        for layer_name, frame in layers.items():
            frame.to_file(path, layer=layer_name, driver="GPKG", index=False)
        return list(layers)


def _column(frame: pd.DataFrame, name: str, *, optional: bool = False) -> str | None:
    matches = [col for col in frame.columns if str(col).casefold() == name.casefold()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous column {name!r}: {matches}")
    if not matches and not optional:
        raise ValueError(f"Required column {name!r} not found; available: {list(frame.columns)}")
    return matches[0] if matches else None


def _missing(value: object) -> bool:
    return bool(pd.isna(value)) or (isinstance(value, str) and not value.strip())


def _number(value: object) -> float | None:
    if _missing(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _id(value: object) -> str | None:
    return None if _missing(value) else str(value)


def _index(frame: pd.DataFrame, layer: str) -> pd.DataFrame:
    col = _column(frame, "MUID")
    ids = frame[col].map(_id)
    if ids.isna().any():
        raise ValueError(f"{layer} contains empty MUID values.")
    if ids.duplicated().any():
        raise ValueError(f"{layer} contains duplicate MUID values after scenario resolution.")
    result = frame.copy(deep=False)
    result.index = pd.Index(ids, name="asset_id")
    return result


def _field(row: pd.Series, column: str | None) -> object:
    return row[column] if column is not None else None


def _check_nodes(nodes: pd.DataFrame, *, scenario: str,
                 excluded: set[str]) -> list[dict]:
    ground_col = _column(nodes, "GroundLevel")
    invert_col = _column(nodes, "InvertLevel")
    records = []
    for asset_id, row in nodes.iterrows():
        ground = _number(row[ground_col])
        invert = _number(row[invert_col])
        depth = ground - invert if ground is not None and invert is not None else None
        if asset_id in excluded:
            status, message = "SKIPPED", "Explicitly excluded node."
        elif depth is None or not math.isfinite(depth):
            status, message = "NOT_EVALUATED", "Missing or invalid ground/invert level."
            depth = None
        elif depth <= 0:
            status, message = "FAIL", "Ground level is at or below the invert level."
        else:
            status, message = "PASS", "Ground level is above the invert level."
        records.append(dict(scenario=scenario, rule_id=NODE_LEVEL, layer="nodes",
                            asset_id=asset_id, status=status, message=message,
                            value=depth, unit="m", ground_level_m=ground, invert_level_m=invert))
    return records


def _end_level(row: pd.Series, col: str | None, node_id: str | None,
               node_levels: dict[str, float | None]) -> tuple[float | None, str, str | None]:
    raw = _field(row, col)
    if not _missing(raw):
        value = _number(raw)
        return value, col, None if value is not None else f"Invalid {col}."
    value = node_levels.get(node_id)
    source = "node.InvertLevel"
    if value is None:
        return None, source, f"Missing or invalid invert level for connected node {node_id!r}."
    return value, source, None


def _geometry_length(frame: pd.DataFrame, row: pd.Series) -> float | None:
    """Only use polyline lengths from a declared projected metre CRS."""
    geo_col = getattr(frame, "_geometry_column_name", None)
    crs = getattr(frame, "crs", None)
    if geo_col is None or crs is None or not crs.is_projected:
        return None
    axes = crs.axis_info[:2]
    if len(axes) != 2 or not all(math.isclose(a.unit_conversion_factor, 1.0,
                                               rel_tol=0, abs_tol=1e-9) for a in axes):
        return None
    geom = row[geo_col]
    if geom is None or geom.is_empty or geom.geom_type not in ("LineString", "MultiLineString"):
        return None
    return _number(geom.length)


def _length(frame: pd.DataFrame, row: pd.Series, custom_col: str | None,
            geom_length_col: str | None) -> tuple[float | None, str, str | None]:
    for col in (custom_col, geom_length_col):
        raw = _field(row, col)
        if not _missing(raw):
            value = _number(raw)
            if value is None or value <= 0:
                return None, col, f"Invalid {col}; length must be positive."
            return value, col, None
    value = _geometry_length(frame, row)
    if value is not None and value > 0:
        return value, "geometry", None
    return None, "geometry", "No valid length or metre-based polyline geometry."


def _check_pipes(nodes: pd.DataFrame, links: pd.DataFrame, *, scenario: str,
                 excluded: set[str], include_natural_channels: bool) -> list[dict]:
    invert_col = _column(nodes, "InvertLevel")
    node_levels = {asset_id: _number(value) for asset_id, value in nodes[invert_col].items()}
    from_col = _column(links, "FromNodeID")
    to_col = _column(links, "ToNodeID")
    up_col, down_col, length_col, geo_length_col, type_col = (
        _column(links, name, optional=True)
        for name in ("UpLevel", "DwLevel", "Length", "GeometricLength", "TypeNo")
    )
    records = []
    for asset_id, row in links.iterrows():
        from_id, to_id = _id(row[from_col]), _id(row[to_col])
        item = dict(scenario=scenario, rule_id=PIPE_SLOPE, layer="links",
                    asset_id=asset_id, unit="%", from_node_id=from_id, to_node_id=to_id)
        if asset_id in excluded:
            records.append(dict(item, status="SKIPPED", message="Explicitly excluded link."))
            continue
        if not include_natural_channels and _number(_field(row, type_col)) == 6:
            records.append(dict(item, status="SKIPPED", message="Natural channel (TypeNo=6)."))
            continue
        up, up_source, up_error = _end_level(row, up_col, from_id, node_levels)
        down, down_source, down_error = _end_level(row, down_col, to_id, node_levels)
        length, length_source, length_error = _length(links, row, length_col, geo_length_col)
        errors = [error for error in (up_error, down_error, length_error) if error]
        # Even with explicit link invert levels, a missing reference is not a verified pipe.
        if from_id not in node_levels:
            errors.append(f"Unknown FromNodeID {from_id!r}.")
        if to_id not in node_levels:
            errors.append(f"Unknown ToNodeID {to_id!r}.")
        slope = None
        if not errors:
            slope = ((up - down) / length) * 100.0
            if not math.isfinite(slope):
                errors.append("Computed slope is non-finite.")
                slope = None
        if errors:
            status, message = "NOT_EVALUATED", " ".join(errors)
        elif slope <= 0:
            status, message = "FAIL", "Pipe has zero or negative slope in FromNodeID → ToNodeID direction."
        else:
            status, message = "PASS", "Pipe slope is positive."
        records.append(dict(item, status=status, message=message, value=slope,
                            up_level_m=up, down_level_m=down, length_m=length,
                            up_level_source=up_source, down_level_source=down_source,
                            length_source=length_source))
    return records


def _spatial_issues(checks: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> dict[str, gpd.GeoDataFrame]:
    spatial = {}
    for layer, frame in frames.items():
        geometry_column = getattr(frame, "_geometry_column_name", None)
        if geometry_column is None:
            continue  # Tabular input is supported without GeoPandas.
        import geopandas as gpd
        issues = checks.loc[(checks.layer == layer) & checks.status.isin(("FAIL", "NOT_EVALUATED"))].copy()
        geometries = frame[geometry_column].reindex(issues.asset_id).reset_index(drop=True)
        spatial[layer] = gpd.GeoDataFrame(issues.reset_index(drop=True),
                                          geometry=geometries, crs=frame.crs)
    return spatial


def validate_frames(nodes: pd.DataFrame, links: pd.DataFrame, *, scenario: str = "Base",
                    exclude_node_ids: Iterable[str] = (), exclude_link_ids: Iterable[str] = (),
                    include_natural_channels: bool = False) -> MPlusQAReport:
    """Validate already scenario-resolved node and link tables.

    Assumes elevations and stored lengths are in metres. Null/blank pipe
    invert overrides inherit the corresponding node invert, while malformed
    overrides are not silently replaced. User-defined lengths take priority
    over geometric lengths. Cached Slope_C is deliberately not used.

    All nodes and links are checked by default, except recognised natural
    channels (TypeNo=6). Pressure mains, siphons and inactive links can be
    explicitly excluded; they are not automatically classified in v1.
    """
    if isinstance(exclude_node_ids, str) or isinstance(exclude_link_ids, str):
        raise TypeError("Exclusions must be iterables of IDs, not a single string.")
    nodes = _index(nodes, "nodes")
    links = _index(links, "links")
    excluded_nodes = set(map(str, exclude_node_ids))
    excluded_links = set(map(str, exclude_link_ids))
    for layer, excluded, frame in (("nodes", excluded_nodes, nodes), ("links", excluded_links, links)):
        unknown = excluded - set(frame.index)
        if unknown:
            raise ValueError(f"Unknown excluded {layer} MUIDs: {sorted(unknown)}")
    checks = pd.DataFrame.from_records(
        _check_nodes(nodes, scenario=scenario, excluded=excluded_nodes)
        + _check_pipes(nodes, links, scenario=scenario, excluded=excluded_links,
                       include_natural_channels=include_natural_channels),
        columns=CHECK_COLUMNS,
    )
    return MPlusQAReport(scenario, checks, _spatial_issues(checks, {"nodes": nodes, "links": links}))


def validate_topology(topology: MPlusTopology, **kwargs) -> MPlusQAReport:
    """Run QA against an existing Kalden scenario-resolved MPlusTopology."""
    return validate_frames(topology.nodes, topology.links, scenario=topology.scenario, **kwargs)


def validate_model(model: MPlusModel | str | PathLike[str], *, scenario: str = "Base",
                   crs: str = "EPSG:2056", **kwargs) -> MPlusQAReport:
    """Load only resolved nodes and links through Kalden, then run QA.

    This avoids full topology construction, which can reject broken endpoint
    references before QA can report them. Save and close MIKE+ before reading.
    CRS assigns the model CRS as in MPlusModel, not a reprojection.
    """
    if isinstance(model, (str, PathLike)):
        from .mike_plus import MPlusModel
        model = MPlusModel(model)
    nodes = model.fetch_spatial_table("msm_Node", scenario=scenario, crs=crs)
    links = model.fetch_spatial_table("msm_Link", scenario=scenario, crs=crs)
    return validate_frames(nodes, links, scenario=scenario, **kwargs)
