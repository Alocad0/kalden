"""Read-only, scenario-aware quality checks for MIKE+ collection systems.

Use validate_topology() for an existing MPlusTopology, or validate_model()
for a MPlusModel or a .sqlite/.mupp path. No model database is written.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import json
import os
from collections import defaultdict
from tempfile import TemporaryDirectory
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping

import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd
    from .mike_plus import MPlusModel, MPlusTopology

NODE_LEVEL = "NODE_001"
PIPE_SLOPE = "PIPE_001"
PIPE_DIAMETER = "PIPE_002"
TOPO_DISCONNECTED = "TOPO_001"
TOPO_CYCLE = "TOPO_002"
CATCH_UNCONNECTED = "CATCH_002"


@dataclass(frozen=True)
class QARule:
    """Public metadata for a GUI checkbox; no GUI dependency."""
    rule_id: str
    title: str
    layer: str
    severity: str
    description: str
    requires: tuple[str, ...]
    geometry_type: str
    gpkg_layer_name: str  # Human-readable issue layer; never use as a rule key.


_NETWORK = ("nodes", "links", "pumps", "weirs")
RULES = MappingProxyType({rule.rule_id: rule for rule in (
    QARule(NODE_LEVEL, "Ground level > invert level", "nodes", "error",
           "Ground level must be strictly above node invert.", ("nodes",), "Point",
           "Nodes - Ground level at or below invert"),
    QARule(PIPE_SLOPE, "Pipe slope > 0", "links", "warning",
           "Positive geometric slope in the modelled From-to direction.", ("nodes", "links"), "LineString",
           "Pipes - Non-positive slope"),
    QARule(PIPE_DIAMETER, "No downstream diameter reduction", "links", "warning",
           "Compare the downstream circular pipe with the largest incoming circular pipe at non-splitting junctions.", _NETWORK, "LineString",
           "Pipes - Downstream diameter reduction"),
    QARule(TOPO_DISCONNECTED, "Disconnected network components", "nodes", "warning",
           "Flag nodes outside the reference weakly connected network component and isolated nodes.", _NETWORK, "Point",
           "Topology - Disconnected nodes"),
    QARule(TOPO_CYCLE, "Directed network cycles", "nodes", "warning",
           "Flag nodes participating in directed cycles, including self-loops.", _NETWORK, "Point",
           "Topology - Nodes in directed cycles"),
    QARule(CATCH_UNCONNECTED, "Unconnected catchments", "catchments", "error",
           "Each catchment must have at least one valid connection to a resolved node or active link.",
           ("nodes", "links", "catchments", "catchment_connections"), "Polygon",
           "Catchments - No valid connection"),
)})
STATUSES = ("PASS", "FAIL", "NOT_EVALUATED", "SKIPPED")
CHECK_COLUMNS = (
    "scenario", "rule_id", "layer", "asset_id", "severity", "status", "message",
    "value", "unit", "ground_level_m", "invert_level_m",
    "from_node_id", "to_node_id", "up_level_m", "down_level_m", "length_m",
    "up_level_source", "down_level_source", "length_source",
    "junction_id", "upstream_ids", "upstream_diameter_m", "downstream_diameter_m",
    "component_id", "component_size", "component_count", "reference_component",
    "connection_count", "valid_connection_count", "invalid_connection_count",
    "unknown_connection_count", "target_ids",
)
_FLOAT_COLUMNS = {"value", "ground_level_m", "invert_level_m", "up_level_m", "down_level_m",
                  "length_m", "upstream_diameter_m", "downstream_diameter_m"}
_INT_COLUMNS = {"component_size", "component_count", "connection_count", "valid_connection_count",
                "invalid_connection_count", "unknown_connection_count"}
_ISSUE_STATUSES = ("FAIL", "NOT_EVALUATED")


def list_rules() -> tuple[QARule, ...]:
    """Ordered, immutable rule metadata used by front ends."""
    return tuple(RULES.values())


def _select_rules(rules: Iterable[str] | None) -> tuple[str, ...]:
    if rules is None:
        return tuple(RULES)
    if isinstance(rules, str):
        raise TypeError("rules must be a sequence of rule IDs, not a string")
    selected = tuple(rules)
    if not selected:
        raise ValueError("Select at least one QA rule.")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate QA rule IDs.")
    unknown = set(selected) - RULES.keys()
    if unknown:
        raise ValueError(f"Unknown QA rules: {sorted(unknown)}")
    return selected


@dataclass
class MPlusQAReport:
    """Stable tabular results and issue layers (one GeoDataFrame per rule)."""
    scenario: str
    checks: pd.DataFrame
    selected_rules: tuple[str, ...]
    spatial_by_rule: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    rule_errors: dict[str, str] = field(default_factory=dict)
    rule_notes: dict[str, str] = field(default_factory=dict)
    incomplete_rules: set[str] = field(default_factory=set)
    source_model: str | None = None
    run_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def issues(self) -> pd.DataFrame:
        return self.checks.loc[self.checks.status.isin(_ISSUE_STATUSES)].copy()

    @property
    def spatial(self) -> dict[str, gpd.GeoDataFrame]:
        """Compatibility view grouped by asset layer; prefer spatial_by_rule for GUI."""
        if not self.spatial_by_rule:
            return {}
        import geopandas as gpd
        groups = defaultdict(list)
        for rule_id, frame in self.spatial_by_rule.items():
            groups[RULES[rule_id].layer].append(frame)
        return {name: gpd.GeoDataFrame(pd.concat(frames, ignore_index=True),
                                      geometry="geometry", crs=frames[0].crs)
                for name, frames in groups.items()}

    @property
    def summary(self) -> pd.DataFrame:
        rows = []
        for rule_id in self.selected_rules:
            rule = RULES[rule_id]
            records = self.checks.loc[self.checks.rule_id == rule_id]
            counts = records.status.value_counts()
            issues = int(counts.get("FAIL", 0) + counts.get("NOT_EVALUATED", 0))
            frame = self.spatial_by_rule.get(rule_id)
            located = 0 if frame is None else int((frame.geometry.notna() & ~frame.geometry.is_empty).sum())
            if rule_id in self.rule_errors:
                outcome = "ERROR"
            elif rule_id in self.incomplete_rules or counts.get("NOT_EVALUATED", 0):
                outcome = "INCOMPLETE"
            elif counts.get("FAIL", 0):
                outcome = "FINDINGS"
            elif not len(records):
                outcome = "NO_ASSETS"
            elif not counts.get("PASS", 0):
                outcome = "NOT_APPLICABLE"
            else:
                outcome = "PASS"
            rows.append(dict(source_model=self.source_model, run_at_utc=self.run_at_utc,
                             scenario=self.scenario, rule_id=rule_id, layer=rule.layer,
                             gpkg_layer_name=rule.gpkg_layer_name,
                             description=rule.title, severity=rule.severity, outcome=outcome,
                             total=len(records), **{status.lower(): int(counts.get(status, 0)) for status in STATUSES},
                             located_issues=located, unlocated_issues=issues-located,
                             note=self.rule_errors.get(rule_id, self.rule_notes.get(rule_id, ""))))
        return pd.DataFrame(rows)

    @property
    def passed(self) -> bool:
        """Strict clean run; warnings are findings, not hydraulic invalidity."""
        return bool((self.summary.outcome == "PASS").all())

    def for_layer(self, layer: str) -> pd.DataFrame:
        if layer not in {r.layer for r in RULES.values()}:
            raise ValueError(f"Unknown QA asset layer: {layer!r}")
        return self.issues.loc[self.issues.layer == layer].copy()

    def for_rule(self, rule_id: str, *, issues_only: bool = True) -> pd.DataFrame:
        if rule_id not in self.selected_rules:
            raise ValueError(f"Rule {rule_id!r} was not selected.")
        frame = self.issues if issues_only else self.checks
        return frame.loc[frame.rule_id == rule_id].copy()

    def to_csv(self, directory: str | PathLike[str]) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, table in (("summary", self.summary), ("checks", self.checks), ("issues", self.issues)):
            table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")

    def to_geopackage(self, path: str | PathLike[str], *, overwrite: bool = False) -> list[str]:
        """Write a complete report, including empty rule layers and qa_summary.

        Human-readable layer names come from the rule registry; qa_summary
        maps each stable rule_id to its actual gpkg_layer_name.
        Findings without usable geometry are retained as null-geometry rows.
        The file is staged beside the destination; existing outputs are not
        replaced unless overwrite=True and *every* layer was written.
        """
        import fiona
        path = Path(path)
        if path.suffix.lower() != ".gpkg":
            raise ValueError("Expected a .gpkg output path.")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite {path}")
        missing = set(self.selected_rules) - self.spatial_by_rule.keys()
        if missing:
            raise ValueError(f"Need spatial input or an explicit CRS for rule layers: {sorted(missing)}")
        def refuse_active_sidecars():
            existing = [str(path) + suffix for suffix in ("-wal", "-shm", "-journal")
                        if Path(str(path) + suffix).exists()]
            if existing:
                raise RuntimeError(f"Destination appears active or needs SQLite recovery: {existing}")
        refuse_active_sidecars()
        path.parent.mkdir(parents=True, exist_ok=True)
        names = [RULES[rule_id].gpkg_layer_name for rule_id in self.selected_rules]
        # GeoPackage table names are case-insensitive. Keep the summary reserved.
        folded = {name.casefold() for name in names}
        if any(not name.strip() for name in names) or len(folded) != len(names) or "qa_summary" in folded:
            raise ValueError("QA GeoPackage layer names must be nonblank, unique and not qa_summary.")
        with TemporaryDirectory(prefix=".kalden_qa_", dir=path.parent) as temp:
            staged = Path(temp) / "qa.gpkg"
            for rule_id, name in zip(self.selected_rules, names):
                frame = self.spatial_by_rule[rule_id]
                if frame.crs is None:
                    raise ValueError(f"No CRS defined for {rule_id}.")
                _write_rule_layer(frame, staged, name, RULES[rule_id].geometry_type)
            # A nonspatial summary preserves the distinction between clean, skipped and failed execution.
            summary = self.summary
            counts = {"total", "pass", "fail", "not_evaluated", "skipped", "located_issues", "unlocated_issues"}
            schema = {"geometry": "None", "properties": {col: "int" if col in counts else "str" for col in summary.columns}}
            with fiona.open(staged, "w", driver="GPKG", layer="qa_summary", schema=schema, encoding="UTF-8") as sink:
                sink.writerecords({"geometry": None, "properties": row} for row in summary.to_dict("records"))
            if set(fiona.listlayers(staged)) != set(names + ["qa_summary"]):
                raise RuntimeError("The staged QA package does not contain every expected layer.")
            refuse_active_sidecars()
            if overwrite:
                os.replace(staged, path)
            else:
                # Reserve the destination exclusively; do not overwrite a file created concurrently.
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
                try:
                    os.replace(staged, path)
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
        return names + ["qa_summary"]


def _write_rule_layer(frame: gpd.GeoDataFrame, path: Path, name: str, geometry_type: str) -> None:
    """The generic Kalden export_gdf rejects empty frames and swallows errors.

    Use its underlying Fiona/GDAL convention with an explicit schema instead.
    This handles zero findings, missing geometry and stable attribute types.
    """
    import fiona
    from shapely.geometry import mapping
    geometry = frame.geometry
    kinds = set(geometry.dropna().geom_type)
    kind = next(iter(kinds)) if len(kinds) == 1 else (geometry_type if not kinds else "Unknown")
    if kind != "Unknown" and any(g.has_z for g in geometry.dropna() if not g.is_empty):
        kind = f"3D {kind}"
    schema = {"geometry": kind, "properties": {
        col: "float" if col in _FLOAT_COLUMNS else "int" if col in _INT_COLUMNS else "str"
        for col in CHECK_COLUMNS}}
    def properties(row):
        return {col: None if _missing(row[col]) else (float(row[col]) if col in _FLOAT_COLUMNS
                else int(row[col]) if col in _INT_COLUMNS else str(row[col])) for col in CHECK_COLUMNS}
    with fiona.open(path, "w", driver="GPKG", layer=name, schema=schema,
                    crs_wkt=frame.crs.to_wkt(), encoding="UTF-8") as sink:
        sink.writerecords({"geometry": None if geom is None or geom.is_empty else mapping(geom),
                           "properties": properties(row)}
                          for (_, row), geom in zip(frame.iterrows(), geometry))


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



@dataclass
class _Network:
    graph: object
    invalid_edges: list[tuple[str, str, str | None, str | None]]
    invalid_nodes: set[str]


def _flag(value: object) -> bool | None:
    if _missing(value):
        return None
    if str(value).strip().lower() in ("true", "yes"):
        return True
    if str(value).strip().lower() in ("false", "no"):
        return False
    number = _number(value)
    return bool(number) if number in (0, 1) else None


def _active(row: pd.Series, enabled_col: str | None) -> bool:
    # Absence of an explicit disabled flag is treated as active.
    return _flag(_field(row, enabled_col)) is not False


def _build_network(frames: Mapping[str, pd.DataFrame]) -> _Network:
    """Mirror Kalden's link/pump/weir directed graph, adding active-state QA.

    Unlike the ordinary topology builder, remember bad endpoints rather than
    silently dropping them. Never invent a node for an unresolved reference.
    """
    import networkx as nx
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(frames["nodes"].index)
    invalid = []
    for layer in ("links", "pumps", "weirs"):
        frame = frames[layer]
        if frame.empty:
            continue
        a_col = _column(frame, "FromNodeID")
        b_col = _column(frame, "ToNodeID")
        enabled_col = _column(frame, "Enabled", optional=True)
        for asset_id, row in frame.iterrows():
            if not _active(row, enabled_col):
                continue
            a, b = _id(row[a_col]), _id(row[b_col])
            if a not in graph or b not in graph:
                invalid.append((layer, asset_id, a, b))
                continue
            graph.add_edge(a, b, key=(layer, asset_id), layer=layer, asset_id=asset_id)
    return _Network(graph, invalid, {n for _, _, a, b in invalid for n in (a, b) if n in graph})


def _network_note(network: _Network) -> str:
    if not network.invalid_edges:
        return ""
    samples = ", ".join(f"{layer}:{asset_id}" for layer, asset_id, _, _ in network.invalid_edges[:8])
    return (f"{len(network.invalid_edges)} active edge(s) omitted because their endpoints are unresolved: {samples}. "
            "Topology results describe the remaining known network and are incomplete.")


def _shape_class(row: pd.Series, type_col: str | None, pressure_col: str | None) -> str:
    if _flag(_field(row, pressure_col)) is True:
        return "pressure main"
    type_no = _number(_field(row, type_col))
    if type_no == 1:
        return "circular"
    if type_no in (2, 3, 4, 5, 6):
        return "non-circular"
    return "unknown shape"


def _check_diameter(frames: Mapping[str, pd.DataFrame], network: _Network, *,
                    scenario: str, excluded: set[str]) -> list[dict]:
    """One result per downstream pipe; compare only direct circular gravity transitions."""
    links = frames["links"]
    graph = network.graph
    a_col = _column(links, "FromNodeID")
    b_col = _column(links, "ToNodeID")
    d_col = _column(links, "Diameter")
    type_col = _column(links, "TypeNo", optional=True)
    pressure_col = _column(links, "PMApprNo", optional=True)
    enabled_col = _column(links, "Enabled", optional=True)
    # Pre-compute facts once, rather than repeatedly indexing whole tables at junctions.
    shapes, diameters = {}, {}
    for uid, row in links.iterrows():
        shapes[uid] = _shape_class(row, type_col, pressure_col)
        d = _number(row[d_col])
        diameters[uid] = d if d is not None and d > 0 else None
    results = []
    for uid, row in links.iterrows():
        a, b = _id(row[a_col]), _id(row[b_col])
        d = diameters[uid]
        rec = dict(scenario=scenario, rule_id=PIPE_DIAMETER, layer="links", asset_id=uid,
                   value=None, unit="m", from_node_id=a, to_node_id=b, junction_id=a,
                   downstream_diameter_m=d)
        if uid in excluded or not _active(row, enabled_col):
            status, message = "SKIPPED", "Explicitly excluded or inactive link."
        elif shapes[uid] in ("non-circular", "pressure main"):
            status, message = "SKIPPED", f"Not a circular gravity pipe ({shapes[uid]})."
        elif shapes[uid] == "unknown shape":
            status, message = "NOT_EVALUATED", "Missing or unknown pipe TypeNo; diameter is not safely comparable."
        elif a not in graph or b not in graph:
            status, message = "NOT_EVALUATED", "Link has an unresolved endpoint."
        elif a == b:
            status, message = "SKIPPED", "Self-loop; see directed cycle rule."
        elif graph.out_degree(a) != 1:
            status, message = "SKIPPED", "Multiple outgoing active connections; flow split makes diameter comparison ambiguous."
        elif a in network.invalid_nodes:
            status, message = "NOT_EVALUATED", "A junction edge has unresolved endpoints; local topology is incomplete."
        else:
            incoming = [data["asset_id"] for _, _, data in graph.in_edges(a, data=True)
                        if data["layer"] == "links" and data["asset_id"] != uid]
            circular = sorted(i for i in incoming if shapes[i] == "circular")
            known = [diameters[i] for i in circular if diameters[i] is not None]
            unknown = any(shapes[i] == "unknown shape" or
                          (shapes[i] == "circular" and diameters[i] is None) for i in incoming)
            rec["upstream_ids"] = json.dumps(circular, ensure_ascii=False)
            limit = max(known) if known else None
            rec["upstream_diameter_m"] = limit
            if not circular and not unknown:
                status, message = "SKIPPED", "No directly incoming comparable circular gravity pipe."
            elif d is None:
                status, message = "NOT_EVALUATED", "Missing or invalid downstream diameter."
            elif limit is not None and d < limit:
                rec["value"] = d - limit
                status, message = "FAIL", "Downstream diameter is smaller than the largest known incoming circular pipe."
            elif unknown:
                status, message = "NOT_EVALUATED", "One or more incoming pipe shapes or circular diameters are unknown."
            else:
                rec["value"] = d - limit
                status, message = "PASS", "Downstream diameter is at least the largest incoming circular diameter."
        results.append(dict(rec, status=status, message=message))
    return results


def _check_disconnected(nodes: pd.DataFrame, network: _Network, *, scenario: str,
                        excluded: set[str], reference_nodes: set[str]) -> tuple[list[dict], str]:
    import networkx as nx
    graph = network.graph
    missing = reference_nodes - set(graph.nodes)
    if missing:
        raise ValueError(f"Unknown reference node IDs: {sorted(missing)}")
    components = sorted((sorted(c) for c in nx.weakly_connected_components(graph)),
                        key=lambda c: (-len(c), c[0]))
    refs = ({i for i, c in enumerate(components, 1) if set(c) & reference_nodes}
            if reference_nodes else ({1} if components else set()))
    lookup = {uid: (i, len(c)) for i, c in enumerate(components, 1) for uid in c}
    note = ("Reference components contain the supplied reference nodes." if reference_nodes else
            "Reference is the largest weakly connected component (by node count; ties broken by smallest MUID).")
    if not reference_nodes and len(components) > 1 and len(components[0]) == len(components[1]):
        note += " Largest components tie; the reference choice is arbitrary."
    records = []
    for uid in nodes.index:
        cid, size = lookup[uid]
        isolated = graph.degree(uid) == 0
        if uid in excluded:
            status, message = "SKIPPED", "Explicitly excluded node."
        elif isolated and uid in network.invalid_nodes:
            status, message = "NOT_EVALUATED", "No valid active edges; at least one adjacent edge has an unresolved endpoint."
        elif isolated:
            status, message = "FAIL", "Isolated node has no active connecting edge."
        elif cid not in refs:
            status, message = "FAIL", "Node belongs to a component outside the reference network(s)."
        elif uid in network.invalid_nodes:
            status, message = "NOT_EVALUATED", "Node is connected but an adjacent edge has an unresolved endpoint."
        else:
            status, message = "PASS", "Node belongs to a reference network component."
        records.append(dict(scenario=scenario, rule_id=TOPO_DISCONNECTED, layer="nodes", asset_id=uid,
                            status=status, message=message, value=size, unit="nodes",
                            component_id=f"W{cid:04d}", component_size=size, component_count=len(components),
                            reference_component="yes" if cid in refs else "no"))
    return records, note


def _check_cycles(nodes: pd.DataFrame, network: _Network, *, scenario: str, excluded: set[str]) -> list[dict]:
    import networkx as nx
    graph = network.graph
    # Strongly connected components are linear-time and avoid exponential
    # enumeration of simple cycles in large branched collection networks.
    groups = sorted((sorted(c) for c in nx.strongly_connected_components(graph)
                     if len(c) > 1 or any(graph.has_edge(n, n) for n in c)), key=lambda c: c[0])
    membership = {uid: (i, len(c)) for i, c in enumerate(groups, 1) for uid in c}
    records = []
    for uid in nodes.index:
        group = membership.get(uid)
        if uid in excluded:
            status, message = "SKIPPED", "Explicitly excluded node."
        elif group is not None:
            status, message = "FAIL", "Node participates in a directed cycle (including possible self-loop)."
        elif uid in network.invalid_nodes:
            status, message = "NOT_EVALUATED", "Adjacent edge has an unresolved endpoint."
        else:
            status, message = "PASS", "No directed cycle found through node."
        records.append(dict(scenario=scenario, rule_id=TOPO_CYCLE, layer="nodes", asset_id=uid,
                            status=status, message=message, unit="nodes", value=group[1] if group else 0,
                            component_id=f"C{group[0]:04d}" if group else None,
                            component_size=group[1] if group else None, component_count=len(groups)))
    return records


def _check_catchments(frames: Mapping[str, pd.DataFrame], *, scenario: str,
                      excluded: set[str]) -> list[dict]:
    catches, conns, links = (frames[name] for name in ("catchments", "catchment_connections", "links"))
    nodes = set(frames["nodes"].index)
    catch_col = _column(conns, "CatchID")
    node_col = _column(conns, "NodeID", optional=True)
    link_col = _column(conns, "LinkID", optional=True)
    type_col = _column(conns, "TypeNo", optional=True)
    enabled = _column(conns, "Enabled", optional=True)
    if node_col is None and link_col is None:
        raise ValueError("Catchment connections need NodeID or LinkID.")
    a_col, b_col, le = (_column(links, field, optional=field == "Enabled")
                       for field in ("FromNodeID", "ToNodeID", "Enabled"))
    valid_links = {uid for uid, row in links.iterrows() if _active(row, le)
                   and _id(row[a_col]) in nodes and _id(row[b_col]) in nodes}
    groups = defaultdict(list)
    for _, row in conns.iterrows():
        if _active(row, enabled):
            groups[_id(row[catch_col])].append(row)
    records = []
    for uid in catches.index:
        group = groups[uid]
        valid = invalid = unknown = 0
        targets = []
        for row in group:
            n, l = _id(_field(row, node_col)), _id(_field(row, link_col))
            type_value = _field(row, type_col)
            type_no = _number(type_value)
            if type_no == 1:
                target_type, target = "node", n
                available = node_col is not None
            elif type_no in (2, 3):
                target_type, target = "link", l
                available = link_col is not None
            elif _missing(type_value):
                # Legacy/schema without discriminator: infer only from an unambiguous reference.
                if n is not None and l is None:
                    target_type, target, available = "node", n, True
                elif l is not None and n is None:
                    target_type, target, available = "link", l, True
                elif n is None and l is None:
                    invalid += 1
                    continue
                else:
                    unknown += 1
                    continue
            else:
                unknown += 1
                continue
            if not available:
                unknown += 1
                continue
            targets.append(f"{target_type}:{target}")
            if target in (nodes if target_type == "node" else valid_links):
                valid += 1
            else:
                invalid += 1
        if uid in excluded:
            status, message = "SKIPPED", "Explicitly excluded catchment."
        elif valid:
            status, message = "PASS", "At least one valid connection exists."
            if invalid or unknown:
                message += " Other connection records are invalid or unverified; load allocation is a separate check."
        elif unknown:
            status, message = "NOT_EVALUATED", "Connection type or target fields could not be resolved."
        elif group:
            status, message = "FAIL", "No connection points to an existing node or valid active link."
        else:
            status, message = "FAIL", "No active catchment connection record."
        records.append(dict(scenario=scenario, rule_id=CATCH_UNCONNECTED, layer="catchments", asset_id=uid,
                            status=status, message=message, value=valid, unit="connections",
                            connection_count=len(group), valid_connection_count=valid,
                            invalid_connection_count=invalid, unknown_connection_count=unknown,
                            target_ids=json.dumps(sorted(set(targets)), ensure_ascii=False)))
    return records


def _spatial_by_rule(checks: pd.DataFrame, selected: tuple[str, ...],
                     frames: Mapping[str, pd.DataFrame], crs: str | None) -> dict[str, gpd.GeoDataFrame]:
    result = {}
    fallback_crs = crs or next((getattr(f, "crs", None) for f in frames.values()
                                if getattr(f, "crs", None) is not None), None)
    for rule_id in selected:
        source = frames.get(RULES[rule_id].layer)
        geo_col = getattr(source, "_geometry_column_name", None)
        source_crs = getattr(source, "crs", None) or crs
        if source_crs is None and geo_col is None:
            source_crs = fallback_crs
        if source_crs is None:
            continue
        import geopandas as gpd
        issues = checks.loc[(checks.rule_id == rule_id) & checks.status.isin(_ISSUE_STATUSES)].reset_index(drop=True)
        geoms = (source[geo_col].reindex(issues.asset_id).reset_index(drop=True).tolist()
                 if geo_col is not None else [None] * len(issues))
        result[rule_id] = gpd.GeoDataFrame(issues, geometry=geoms, crs=source_crs)
    return result


_DATA_TABLES = {"nodes": "msm_Node", "links": "msm_Link", "pumps": "msm_Pump",
                "weirs": "msm_Weir", "catchments": "msm_Catchment", "catchment_connections": "msm_CatchCon"}


def _id_set(values: Iterable[str], label: str) -> set[str]:
    if isinstance(values, str):
        raise TypeError(f"{label} must be an iterable of MUIDs, not a string.")
    return set(map(str, values))


def validate_frames(nodes: pd.DataFrame | None = None, links: pd.DataFrame | None = None, *,
                    pumps: pd.DataFrame | None = None, weirs: pd.DataFrame | None = None,
                    catchments: pd.DataFrame | None = None, catchment_connections: pd.DataFrame | None = None,
                    scenario: str = "Base", rules: Iterable[str] | None = None, crs: str | None = None,
                    exclude_node_ids: Iterable[str] = (), exclude_link_ids: Iterable[str] = (),
                    exclude_ids_by_rule: Mapping[str, Iterable[str]] | None = None,
                    include_natural_channels: bool = False,
                    reference_node_ids: Iterable[str] = (), source_model: str | None = None,
                    _load_errors: Mapping[str, str] | None = None,
                    _load_notes: Mapping[str, str] | None = None) -> MPlusQAReport:
    """Validate resolved scenario tables; omitted pumps/weirs mean absent in tabular fixtures.

    Production model reads explicitly load required structures. Missing required
    inputs/schema yield rule-level errors; one failing rule cannot suppress others.
    Exclusions apply only to the subject being reported, never delete graph edges.
    """
    selected = _select_rules(rules)
    needed = {name for r in selected for name in RULES[r].requires}
    raw = dict(nodes=nodes, links=links, pumps=pumps, weirs=weirs,
               catchments=catchments, catchment_connections=catchment_connections)
    errors = dict(_load_errors or {})
    frames = {}
    for name in needed:
        if name in errors:
            continue
        frame = raw[name]
        if frame is None and name in ("pumps", "weirs"):
            frame = pd.DataFrame(columns=["MUID", "FromNodeID", "ToNodeID"])
        if frame is None:
            errors[name] = f"Missing resolved input table {_DATA_TABLES[name]}."
            continue
        try:
            frames[name] = frame if name == "catchment_connections" else _index(frame, name)
        except (ValueError, TypeError, KeyError) as exc:
            errors[name] = str(exc)
    node_exclusions = _id_set(exclude_node_ids, "exclude_node_ids")
    link_exclusions = _id_set(exclude_link_ids, "exclude_link_ids")
    references = _id_set(reference_node_ids, "reference_node_ids")
    by_rule = {r: _id_set(ids, f"exclude_ids_by_rule[{r}]") for r, ids in (exclude_ids_by_rule or {}).items()}
    if set(by_rule) - RULES.keys():
        raise ValueError(f"Unknown excluded rules: {sorted(set(by_rule) - RULES.keys())}")
    report_errors, notes, incomplete = {}, {}, set()
    load_notes = dict(_load_notes or {})
    records = []
    network = None
    graph_error = None
    for rule_id in selected:
        rule = RULES[rule_id]
        if rule.layer in load_notes:
            notes[rule_id] = load_notes[rule.layer]
        unavailable = [f"{name}: {errors[name]}" for name in rule.requires if name in errors]
        if unavailable:
            report_errors[rule_id] = "; ".join(unavailable)
            continue
        excluded = set(by_rule.get(rule_id, ()))
        if rule.layer == "nodes":
            excluded |= node_exclusions
        elif rule.layer == "links":
            excluded |= link_exclusions
        unknown = excluded - set(frames[rule.layer].index)
        if unknown:
            report_errors[rule_id] = f"Unknown excluded {rule.layer} MUIDs: {sorted(unknown)}"
            continue
        try:
            if rule_id in (PIPE_DIAMETER, TOPO_DISCONNECTED, TOPO_CYCLE):
                if graph_error:
                    raise ValueError(graph_error)
                if network is None:
                    try:
                        network = _build_network(frames)
                    except (ValueError, TypeError, KeyError) as exc:
                        graph_error = str(exc)
                        raise
                if network.invalid_edges:
                    incomplete.add(rule_id)
                    notes[rule_id] = " ".join(filter(None, (notes.get(rule_id), _network_note(network))))
            if rule_id == NODE_LEVEL:
                rows = _check_nodes(frames["nodes"], scenario=scenario, excluded=excluded)
            elif rule_id == PIPE_SLOPE:
                rows = _check_pipes(frames["nodes"], frames["links"], scenario=scenario,
                                    excluded=excluded, include_natural_channels=include_natural_channels)
            elif rule_id == PIPE_DIAMETER:
                rows = _check_diameter(frames, network, scenario=scenario, excluded=excluded)
            elif rule_id == TOPO_DISCONNECTED:
                rows, note = _check_disconnected(frames["nodes"], network, scenario=scenario,
                                                  excluded=excluded, reference_nodes=references)
                notes[rule_id] = " ".join(filter(None, (notes.get(rule_id), note)))
            elif rule_id == TOPO_CYCLE:
                rows = _check_cycles(frames["nodes"], network, scenario=scenario, excluded=excluded)
            elif rule_id == CATCH_UNCONNECTED:
                rows = _check_catchments(frames, scenario=scenario, excluded=excluded)
            else:
                raise RuntimeError(f"No implementation for {rule_id}")
            for row in rows:
                row["severity"] = rule.severity
            records.extend(rows)
        except (ValueError, TypeError, KeyError) as exc:
            report_errors[rule_id] = str(exc)
    checks = pd.DataFrame.from_records(records, columns=CHECK_COLUMNS)
    spatial = _spatial_by_rule(checks, selected, frames, crs)
    return MPlusQAReport(scenario, checks, selected, spatial, report_errors, notes, incomplete,
                         source_model=source_model)


def validate_topology(topology: MPlusTopology, **kwargs) -> MPlusQAReport:
    """Use the supplied scenario-resolved topology without mutating it or its graph."""
    return validate_frames(topology.nodes, topology.links, scenario=topology.scenario,
                           pumps=getattr(topology, "pumps", None), weirs=getattr(topology, "weirs", None),
                           catchments=getattr(topology, "catchments", None),
                           catchment_connections=getattr(topology, "catchment_connections", None), **kwargs)


def _validate_loaded(model, *, scenario: str, crs: str, selected: tuple[str, ...], **kwargs):
    data, errors, notes = {}, {}, {}
    needed = {name for r in selected for name in RULES[r].requires}
    spatial_layers = {RULES[r].layer for r in selected}
    for name, table in _DATA_TABLES.items():
        if name not in needed:
            continue
        try:
            if name not in spatial_layers:
                data[name] = model.fetch_table(table, scenario=scenario)
            else:
                try:
                    data[name] = model.fetch_spatial_table(table, scenario=scenario, crs=crs)
                except Exception as spatial_error:
                    # A bad geometry (or an absent Geometry column) should not hide
                    # otherwise usable attribute checks. Export those findings as NULL geometry.
                    data[name] = model.fetch_table(table, scenario=scenario)
                    notes[name] = (f"Geometry read failed ({type(spatial_error).__name__}: {spatial_error}); "
                                   "attribute-only fallback. Findings have no mapped geometry.")
        except Exception as exc:
            # Per-table failures become explicit rule-level errors in the GUI, never false passes.
            errors[name] = f"{type(exc).__name__}: {exc}"
    return validate_frames(**data, scenario=scenario, crs=crs, rules=selected,
                           _load_errors=errors, _load_notes=notes, **kwargs)


def validate_model(model: MPlusModel | str | PathLike[str], *, scenario: str = "Base",
                   crs: str = "EPSG:2056", rules: Iterable[str] | None = None, **kwargs) -> MPlusQAReport:
    """Read only the selected rules' tables, on a single stable Kalden snapshot.

    Use the existing copied_sqlite_connection to honour its active-sidecar and
    read-only safety checks. The snapshot is passed to an ordinary MPlusModel,
    preserving Kalden scenario resolution without modifying the source.
    """
    selected = _select_rules(rules)
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("Specify a named MIKE+ scenario (for example 'Base').")
    if isinstance(model, (str, PathLike)):
        from .mike_plus import resolve_mplus_database_path
        source_path = resolve_mplus_database_path(model)
    else:
        source_path = getattr(model, "db_path", None)
    if source_path is not None:
        from .mike_plus import MPlusModel, copied_sqlite_connection
        with copied_sqlite_connection(source_path) as con:
            snapshot_path = Path(next(row[2] for row in con.execute("PRAGMA database_list") if row[1] == "main"))
            snapshot = MPlusModel(snapshot_path)
            if scenario.casefold() != "base" and not any(
                    item.name.casefold() == scenario.casefold() for item in snapshot.scenarios):
                raise ValueError(f"Unknown MIKE+ scenario {scenario!r}.")
            kwargs.setdefault("source_model", Path(source_path).name)
            return _validate_loaded(snapshot, scenario=scenario, crs=crs, selected=selected, **kwargs)
    # Also accept a compatible reader or in-memory fixture with no db_path.
    return _validate_loaded(model, scenario=scenario, crs=crs, selected=selected, **kwargs)
