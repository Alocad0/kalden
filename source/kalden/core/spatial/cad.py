"""Unified CAD (DXF/DWG) spatial and graphical extraction for Kalden (Python 3.10+).

Install: pip install ezdxf geopandas shapely pyogrio
Optional DWG support: pip install dwgtodxf
DWG input uses dwgtodxf (a native Python extension); no ODA executable.
The decoder is a beta dependency; validate conversion on representative files.

ACIS entities are exported as projected edge wireframes, not full solids.
Coordinates and measurements are 2D, in the original drawing units. The CRS
argument labels existing coordinates; it does not georeference a local drawing.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import ezdxf
import geopandas as gpd
import pandas as pd
from ezdxf.addons import geo
from ezdxf.addons.drawing.properties import RenderContext
from ezdxf import disassemble
from ezdxf.acis import api as acis
from ezdxf.acis.entities import Edge, Face
from ezdxf.path import make_path
from ezdxf.math import Vec3
from ezdxf.protocols import SupportsVirtualEntities, virtual_entities
from shapely import force_2d
from shapely.geometry import Point, Polygon, LineString, MultiLineString, shape
from shapely.ops import unary_union


class CADFile:
    """Read CAD modelspace and expose one GeoDataFrame per entity type.

    Input format is inferred from the case-insensitive file extension.
    DXF needs no DWG decoder dependency.
    TEXT, MTEXT, ATTRIB and ATTDEF share the TEXT output layer.
    """

    SUPPORTED_TYPES = (
        "LINE", "LWPOLYLINE", "POLYLINE", "POINT", "HATCH", "CIRCLE",
        "ARC", "ELLIPSE", "SPLINE", "TEXT", "MTEXT", "INSERT",
        "SOLID", "TRACE", "3DFACE", "MESH", "ATTRIB", "ATTDEF",
        "3DSOLID", "BODY", "REGION",
    )
    ACIS_TYPES = {"3DSOLID", "BODY", "REGION"}
    CURVE_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "ELLIPSE", "SPLINE"}
    EXTRA_COLUMNS = {
        **dict.fromkeys(CURVE_TYPES, ("length",)),
        "HATCH": ("pattern", "area"),
        "MESH": ("length",),
        "CIRCLE": ("radius",),
        "TEXT": ("text", "raw_text", "height", "rotation"),
        **dict.fromkeys(ACIS_TYPES, ("length", "edge_count", "omitted_edges", "curved_faces", "extraction_status")),
        "POLYLINE": ("length", "extraction_status"),
        "INSERT": ("block_name", "rotation", "attributes"),
    }
    # All frames share this graphical schema. Values are resolved unless named raw.
    STYLE_FIELDS = {
        "color": "string", "opacity": "Float64", "aci": "Int64",
        "true_color": "Int64", "layer_raw": "string", "visible": "boolean",
        "linewidth": "Float64", "lineweight_raw": "Int64",
        "linetype": "string", "linetype_raw": "string",
        "linetype_scale": "Float64", "linetype_pattern": "string",
        "dash_pattern": "string", "pen": "Int64", "transparency_raw": "Int64",
        "fill_color": "string", "fill_type": "string", "fill_pattern": "string",
        "fill_angle": "Float64", "fill_scale": "Float64",
        "gradient_color1": "string", "gradient_color2": "string",
        "text_style": "string", "font_family": "string", "font_file": "string",
        "font_style": "string", "font_weight": "Int64",
        "text_width_factor": "Float64", "text_oblique": "Float64",
        "text_halign": "Int64", "text_valign": "Int64", "text_attachment": "Int64",
        "text_box_width": "Float64", "point_size": "Float64", "point_mode": "Int64",
        "polyline_width": "Float64", "thickness": "Float64",
    }
    BASE_COLUMNS = ("geometry", "layer", "entity_type", "handle", "block_path", *STYLE_FIELDS)
    QML_STYLES = {"point": "cad_point",
                  "line": "cad_line",
                  "polygon": "cad_polygon",
                  "text": "cad_text"}

    def __init__(self, path, crs=None, *, curve_tolerance=0.01,
                 expand_blocks=True, audit=False, normalize_diameter=True,
                 approximate_curved_edges=False, warn_each=False, background="#FFFFFF"):
        """Load the input immediately.

        curve_tolerance: maximum flattening distance passed to ezdxf, in CAD
            units (curve approximation, not a GIS reprojection tolerance).
        expand_blocks: include transformed contents of INSERT entities as well
            as insertion points. Some entities cannot be virtually transformed.
        audit: run ezdxf audit after loading (may repair drawing);
            audit results are available as self.audit_result.
        """
        self.path = Path(path).expanduser().resolve()
        self.background = background
        self.style_details = []
        self.crs = crs
        self.curve_tolerance = float(curve_tolerance)
        if not math.isfinite(self.curve_tolerance) or self.curve_tolerance <= 0:
            raise ValueError("curve_tolerance must be finite and positive")
        self.expand_blocks = bool(expand_blocks)
        self.normalize_diameter = bool(normalize_diameter)
        self.approximate_curved_edges = bool(approximate_curved_edges)
        self.warn_each = bool(warn_each)
        self.acis_details = []
        self.audit = audit
        self.audit_result = None
        self.features = {}
        self.skipped = Counter()
        self.skip_details = []
        self.seen = Counter()
        self._extracted = False
        self.load()

    def load(self):
        """Load DWG through dwgtodxf, or DXF directly; reset extracted features."""
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        suffix = self.path.suffix.lower()
        if suffix == ".dxf":
            doc = ezdxf.readfile(self.path)
        elif suffix == ".dwg":
            try:
                import dwgtodxf
            except ImportError as exc:
                raise ImportError(
                    "DWG reading requires an approved installation of dwgtodxf. "
                    "Install it with: pip install dwgtodxf"
                ) from exc
            doc = dwgtodxf.read(str(self.path))
        else:
            raise ValueError("Expected a .dwg or .dxf file")
        self.audit_result = doc.audit() if self.audit else None
        self.doc = doc
        self.msp = doc.modelspace()
        self.render_context = RenderContext(doc)
        self.render_context.current_layout_properties.set_colors(self.background)
        self.style_details.clear()
        self.features.clear()
        self.skipped.clear()
        self.skip_details.clear()
        self.seen.clear()
        self.acis_details.clear()
        self._extracted = False

    def describe(self):
        """Print and return counts of top-level modelspace entities."""
        counts = dict(sorted(Counter(e.dxftype() for e in self.msp).items()))
        print(f"Entities in {self.path.name}:")
        for kind, count in counts.items():
            print(f"  {kind}: {count}")
        return counts

    def diagnostics(self):
        """Return JSON-serializable inventory of the decoded drawing and extraction."""
        blocks = []
        for block in self.doc.blocks:
            if block.name.lower().startswith(("*model_space", "*paper_space")):
                continue
            blocks.append({"name": block.name,
                           "entities": dict(Counter(e.dxftype() for e in block)),
                           "xref": bool(block.block.is_xref or block.block.is_xref_overlay),
                           "xref_path": block.block.dxf.get("xref_path", "")})
        return {"layouts": {layout.name: dict(Counter(e.dxftype() for e in layout))
                            for layout in self.doc.layouts},
                "modelspace_by_layer": {layer: dict(counts) for layer, counts in
                                        self._layer_inventory().items()},
                "blocks": blocks, "visited": dict(self.seen),
                "exported": {k: len(v) for k, v in self.features.items()},
                "skipped": dict(self.skipped), "skip_details": self.skip_details,
                "acis_details": self.acis_details, "style_details": self.style_details}

    def _layer_inventory(self):
        result = {}
        for e in self.msp:
            layer = e.dxf.get("layer", "0") if e.dxf.is_supported("layer") else "0"
            result.setdefault(layer, Counter())[e.dxftype()] += 1
        return result

    @staticmethod
    def _point(v):
        return Point(float(v.x), float(v.y))

    @staticmethod
    def _handle(entity):
        seen = set()
        while entity is not None and id(entity) not in seen:
            seen.add(id(entity))
            if entity.dxf.handle:
                return entity.dxf.handle
            entity = entity.source_of_copy
        return None

    def _decode_text(self, value):
        value = ezdxf.decode_dxf_unicode(value)
        if self.normalize_diameter:
            value = value.replace("∅", "Ø").replace("⌀", "Ø")
        return value

    def _skip(self, entity, reason):
        self.skipped[entity.dxftype()] += 1
        self.skip_details.append({"entity_type": entity.dxftype(),
                                  "handle": self._handle(entity),
                                  "layer": entity.dxf.get("layer", "0") if entity.dxf.is_supported("layer") else "0",
                                  "reason": str(reason)})
        if self.warn_each:
            warnings.warn(f"Skipped {entity.dxftype()} ({self._handle(entity)}): {reason}",
                          RuntimeWarning, stacklevel=3)

    def _style_error(self, entity, exc):
        self.style_details.append({"entity_type": entity.dxftype(),
                                   "handle": self._handle(entity), "reason": str(exc)})

    def _properties(self, entity):
        # A styling failure must not discard otherwise valid geometry.
        try:
            props = self.render_context.resolve_all(entity)
            parent = self.render_context.current_block_reference_properties
            layer_props = self.render_context.layers.get(props.layer.lower())
            props.is_visible = bool(props.is_visible and
                (parent is None or parent.is_visible) and
                (layer_props is None or layer_props.is_visible))
            return props
        except Exception as exc:
            self._style_error(entity, exc)
            return None

    def _style(self, entity, props):
        """Extract presentation fields; widths in mm unless explicitly CAD units."""
        dxf = entity.dxf
        def get(name, default=None):
            return dxf.get(name, default) if dxf.is_supported(name) else default
        row = {"aci": get("color", 256), "true_color": get("true_color"),
               "layer_raw": get("layer", "0"), "lineweight_raw": get("lineweight", -1),
               "linetype_raw": get("linetype", "BYLAYER"),
               "transparency_raw": get("transparency"), "thickness": get("thickness")}
        if props is not None:
            pattern = [float(v) for v in props.linetype_pattern]
            row.update(color=props.color[:7].upper(),
                       opacity=int(props.color[7:9], 16) / 255 if len(props.color) == 9 else 1.0,
                       visible=bool(props.is_visible), linewidth=float(props.lineweight),
                       linetype=props.linetype_name, pen=int(props.pen),
                       linetype_scale=float(props.linetype_scale),
                       linetype_pattern=json.dumps(pattern),
                       dash_pattern=";".join(format(v * props.linetype_scale, ".12g") for v in pattern))
            if props.filling is not None:
                f = props.filling
                row.update(fill_type={0: "solid", 1: "pattern", 2: "gradient"}.get(f.type),
                           fill_color=(f.gradient_color1 or props.color[:7]).upper(),
                           fill_pattern=f.name, fill_angle=float(f.angle), fill_scale=float(f.pattern_scale),
                           gradient_color1=f.gradient_color1, gradient_color2=f.gradient_color2)
            elif entity.dxftype() in {"SOLID", "TRACE", "3DFACE"}:
                row.update(fill_type="solid", fill_color=props.color[:7].upper())
            if props.font is not None:
                f = props.font
                row.update(font_family=f.family, font_file=f.filename,
                           font_style=f.style, font_weight=f.weight)
        kind = entity.dxftype()
        if kind in {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}:
            row.update(text_style=get("style", "Standard"), text_width_factor=get("width", 1.0) if kind != "MTEXT" else None,
                       text_oblique=get("oblique"), text_halign=get("halign"), text_valign=get("valign"),
                       text_attachment=get("attachment_point"), text_box_width=get("width") if kind == "MTEXT" else None)
            # Preserve the font specified in the CAD style, even if locally unavailable.
            try:
                style = self.doc.styles.get(row["text_style"])
                row["font_file"] = style.dxf.font or row.get("font_file")
            except (KeyError, ezdxf.DXFError):
                pass
        if kind == "POINT":
            row.update(point_size=float(self.render_context.pdsize), point_mode=int(self.render_context.pdmode))
        if kind == "LWPOLYLINE":
            row["polyline_width"] = get("const_width", 0.0)
        return row

    def _walk(self, entities, block_path=(), inherited_layer=None, active=()):
        """Yield transformed geometry and resolved properties in block context."""
        context = self.render_context
        for entity in entities:
            kind = entity.dxftype()
            layer = entity.dxf.get("layer", "0") if entity.dxf.is_supported("layer") else "0"
            if layer == "0" and inherited_layer is not None:
                layer = inherited_layer
            if kind != "INSERT":
                if kind not in self.SUPPORTED_TYPES and isinstance(entity, SupportsVirtualEntities):
                    if len(active) >= 64:
                        self._skip(entity, "maximum decomposition depth")
                        continue
                    try:
                        children = list(virtual_entities(entity))
                    except Exception as exc:
                        self._skip(entity, f"virtual decomposition failed: {exc}")
                        continue
                    if children:
                        props = self._properties(entity)
                        if props is not None:
                            context.push_state(props)
                        try:
                            yield from self._walk(children, (*block_path, kind), layer,
                                                  (*active, f"entity:{kind}"))
                        finally:
                            if props is not None:
                                context.pop_state()
                    else:
                        self._skip(entity, "no virtual geometry available")
                else:
                    props = self._properties(entity) if kind in self.SUPPORTED_TYPES else None
                    yield entity, props.layer if props else layer, block_path, props
                continue
            inserts = entity.multi_insert() if entity.mcount > 1 else (entity,)
            for insert in inserts:
                props = self._properties(insert)
                effective_layer = props.layer if props else layer
                yield insert, effective_layer, block_path, props
                if not self.expand_blocks:
                    continue
                name = insert.dxf.name
                if name.casefold() in active or len(active) >= 64:
                    self._skip(insert, "cyclic or excessively nested block")
                    continue
                block = self.doc.blocks.get(name)
                if block is None:
                    self._skip(insert, f"missing block definition: {name}")
                    continue
                if block.block.is_xref or block.block.is_xref_overlay:
                    self._skip(insert, f"external reference: {block.block.dxf.get('xref_path', '')}")
                if props is not None:
                    context.push_state(props)
                try:
                    yield from self._walk(insert.attribs, (*block_path, name), effective_layer,
                                          (*active, name.casefold()))
                    try:
                        children = list(insert.virtual_entities(
                            skipped_entity_callback=lambda e, why: self._skip(e, why)))
                    except (ValueError, TypeError, ezdxf.DXFError) as exc:
                        self._skip(insert, str(exc))
                        continue
                    yield from self._walk(children, (*block_path, name), effective_layer,
                                          (*active, name.casefold()))
                finally:
                    if props is not None:
                        context.pop_state()

    def _acis_geometry(self, entity, layer, block_path):
        """Project actual ACIS topological edges to XY; no solid tessellation.

        Unsupported curves can optionally be represented by endpoint chords.
        The report records partial results, including unsupported surfaces.
        ACIS body transforms and deferred INSERT transforms are applied in 3D.
        """
        detail = {"entity_type": entity.dxftype(), "handle": self._handle(entity),
                  "layer": layer, "block_path": "/".join(block_path) or None,
                  "edge_count": 0, "omitted_edges": 0, "curved_faces": 0,
                  "collapsed_edges": 0, "chord_edges": 0}
        self.acis_details.append(detail)
        lines = set()
        try:
            data = entity.acis_data
            # Some converters store the alternate encoding despite DXF version.
            if not data:
                data = entity.sat or entity.sab
            if not data:
                raise ValueError("no ACIS SAT/SAB payload in decoded drawing")
            bodies = acis.load(data)
            if not bodies:
                raise ValueError("ACIS payload contains no supported bodies")
            pending = entity.temporary_transformation().get_matrix()
            for body in bodies:
                matrix = None if body.transform.is_none else body.transform.matrix
                stack = [body]
                seen = set()
                while stack:
                    obj = stack.pop()
                    if obj.is_none or id(obj) in seen:
                        continue
                    seen.add(id(obj))
                    stack.extend(obj.entities())
                    if isinstance(obj, Face) and obj.surface.type != "plane-surface":
                        detail["curved_faces"] += 1
                    if not isinstance(obj, Edge):
                        continue
                    detail["edge_count"] += 1
                    straight = obj.curve.type == "straight-curve"
                    if not straight and not self.approximate_curved_edges:
                        detail["omitted_edges"] += 1
                        continue
                    try:
                        a = Vec3(obj.start_vertex.point.location)
                        b = Vec3(obj.end_vertex.point.location)
                        if matrix is not None:
                            a, b = matrix.transform(a), matrix.transform(b)
                        if pending is not None:
                            a, b = pending.transform(a), pending.transform(b)
                        u, v = (a.x, a.y), (b.x, b.y)
                        if not all(math.isfinite(x) for x in (*u, *v)):
                            raise ValueError("non-finite edge coordinates")
                        if u == v:
                            detail["collapsed_edges"] += 1
                            if not straight:
                                detail["omitted_edges"] += 1
                            continue
                        lines.add(tuple(sorted((u, v))))
                        if not straight:
                            detail["chord_edges"] += 1
                    except (AttributeError, ValueError, TypeError, ArithmeticError):
                        detail["omitted_edges"] += 1
            if not lines:
                raise ValueError("no nonzero XY edges supported by ACIS parser")
            partial = any(detail[k] for k in ("omitted_edges", "curved_faces", "chord_edges"))
            detail["status"] = "partial_wireframe" if partial else "straight_edge_wireframe"
            geom = MultiLineString(sorted(lines))
            return geom, {"length": float(geom.length), "edge_count": detail["edge_count"],
                          "omitted_edges": detail["omitted_edges"], "curved_faces": detail["curved_faces"],
                          "extraction_status": detail["status"]}
        except Exception as exc:
            detail["status"] = "failed"
            detail["reason"] = f"{type(exc).__name__}: {exc}"
            raise ValueError(f"ACIS: {detail['reason']}") from exc

    def _feature(self, entity, layer, block_path):
        kind = entity.dxftype()
        dxf = entity.dxf
        row = {"layer": layer, "entity_type": kind, "handle": self._handle(entity),
               "block_path": "/".join(block_path) or None}
        if kind in self.ACIS_TYPES:
            geom, values = self._acis_geometry(entity, layer, block_path)
            row.update(values)
        elif kind == "POINT":
            geom = self._point(dxf.location)
        elif kind == "CIRCLE":
            # Match Kalden's convention: center point plus radius.
            geom = self._point(entity.ocs().to_wcs(dxf.center))
            row["radius"] = float(dxf.radius)
        elif kind in {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}:
            if kind != "MTEXT":
                _, anchor, _ = entity.get_placement()
                geom = self._point(entity.ocs().to_wcs(anchor))
                row.update(text=self._decode_text(entity.plain_text()), raw_text=dxf.text, height=float(dxf.height),
                           rotation=float(dxf.rotation))
            else:
                geom = self._point(dxf.insert)
                row.update(text=self._decode_text(entity.plain_text()), raw_text=entity.text, height=float(dxf.char_height),
                           rotation=float(entity.get_rotation()))
        elif kind == "INSERT":
            geom = self._point(entity.ocs().to_wcs(dxf.insert))
            row.update(block_name=dxf.name, rotation=float(dxf.rotation),
                       attributes=json.dumps({a.dxf.tag: self._decode_text(a.plain_text()) for a in entity.attribs},
                                             ensure_ascii=False))
        elif kind in {"SOLID", "TRACE", "3DFACE"}:
            vertices = [(v.x, v.y) for v in entity.wcs_vertices(close=True)]
            polygon = Polygon(vertices)
            # Vertical faces collapse to lines in XY; retain their projected edges.
            if polygon.is_valid and polygon.area > 0:
                geom = polygon
            else:
                edges = [LineString([a, b]) for a, b in zip(vertices, vertices[1:]) if a != b]
                if not edges:
                    raise ValueError("face projects to a point")
                geom = unary_union(edges)
        elif kind == "MESH" or (kind == "POLYLINE" and (entity.is_poly_face_mesh or entity.is_polygon_mesh)):
            mesh = disassemble.make_primitive(entity).mesh
            if mesh is None:
                raise ValueError("mesh has no supported geometry")
            edges = set()
            for face in mesh.faces:
                for i, a in enumerate(face):
                    b = face[(i + 1) % len(face)]
                    if a != b:
                        edges.add(tuple(sorted((a, b))))
            lines = []
            for a, b in sorted(edges):
                u, v = mesh.vertices[a], mesh.vertices[b]
                if (u.x, u.y) != (v.x, v.y):
                    lines.append([(u.x, u.y), (v.x, v.y)])
            if not lines:
                raise ValueError("mesh has no nonzero XY edges")
            geom = MultiLineString(lines)
            row["length"] = float(geom.length)
            if kind == "POLYLINE":
                row["extraction_status"] = "mesh_edges"
        elif kind == "POLYLINE":
            # Avoid geo.proxy's limited handling of legacy 3D polylines.
            if entity.is_3d_polyline:
                points = list(entity.points_in_wcs())
                if entity.is_closed and points and points[0] != points[-1]:
                    points.append(points[0])
            else:
                points = list(make_path(entity).flattening(self.curve_tolerance))
                if not points and not entity.has_arc:
                    points = list(entity.points_in_wcs())
            xy = []
            for v in points:
                if not xy or xy[-1] != (v.x, v.y):
                    xy.append((v.x, v.y))
            if not xy:
                raise ValueError(f"{entity.get_mode()}: no usable vertices")
            if len(xy) == 1:
                geom = Point(xy[0])
                row["extraction_status"] = "collapsed_xy_point"
            else:
                geom = LineString(xy)
                row["extraction_status"] = "projected_line"
            row["length"] = float(geom.length)
        elif kind in self.CURVE_TYPES or kind == "HATCH":
            proxy = geo.proxy(entity, distance=self.curve_tolerance,
                              force_line_string=(kind != "HATCH"))
            geom = force_2d(shape(proxy.__geo_interface__))
            if kind == "HATCH":
                row.update(pattern=dxf.pattern_name, area=float(geom.area))
            else:
                row["length"] = float(geom.length)
        else:
            raise TypeError(f"Unsupported entity type: {kind}")
        if geom.is_empty or not geom.is_valid or not all(math.isfinite(v) for v in geom.bounds):
            raise ValueError("empty, invalid or non-finite 2D geometry")
        row["geometry"] = geom
        return row

    def extract_features(self, feature_type_list=None):
        """Extract selected types, defaulting to all supported types.

        Returns the updated dict of GeoDataFrames. Like Kalden, requesting TEXT
        or MTEXT selects text and attribute entities together under TEXT. Re-extracting
        a type replaces its previous frame. Unsupported modelspace types and
        failed conversions are recorded in self.skipped for this extraction.
        """
        if isinstance(feature_type_list, str):
            feature_type_list = [feature_type_list]
        requested = set(self.SUPPORTED_TYPES if feature_type_list is None
                        else (str(t).upper() for t in feature_type_list))
        unknown = requested.difference(self.SUPPORTED_TYPES)
        if unknown:
            raise ValueError(f"Unsupported requested types: {', '.join(sorted(unknown))}")
        if requested.intersection({"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}):
            requested.update({"TEXT", "MTEXT", "ATTRIB", "ATTDEF"})
        keys = dict.fromkeys("TEXT" if t in {"MTEXT", "ATTRIB", "ATTDEF"} else t
                             for t in self.SUPPORTED_TYPES if t in requested)
        rows = {key: [] for key in keys}
        self.skipped.clear()
        self.skip_details.clear()
        self.seen.clear()
        self.acis_details.clear()
        self.style_details.clear()
        for entity, layer, block_path, props in self._walk(self.msp):
            kind = entity.dxftype()
            self.seen[kind] += 1
            if kind not in self.SUPPORTED_TYPES:
                self._skip(entity, "unsupported entity type")
                continue
            if kind not in requested:
                continue
            try:
                row = self._feature(entity, layer, block_path)
            except (ValueError, TypeError, ArithmeticError, NotImplementedError,
                    ezdxf.DXFError, AttributeError, IndexError, RuntimeError) as exc:
                self._skip(entity, str(exc))
                continue
            try:
                row.update(self._style(entity, props))
            except Exception as exc:
                self._style_error(entity, exc)
            rows["TEXT" if kind in {"MTEXT", "ATTRIB", "ATTDEF"} else kind].append(row)
        for key, records in rows.items():
            columns = [*self.BASE_COLUMNS, *self.EXTRA_COLUMNS.get(key, ())]
            self.features[key] = gpd.GeoDataFrame(records, columns=columns,
                                                   geometry="geometry", crs=self.crs)
            for name, dtype in self.STYLE_FIELDS.items():
                self.features[key][name] = self.features[key][name].astype(dtype)
        self._extracted = True
        partial = sum(d.get("status") == "partial_wireframe" for d in self.acis_details)
        if partial:
            warnings.warn(f"{partial} ACIS entities exported as partial wireframes; see diagnostics().", RuntimeWarning, stacklevel=2)
        if self.skipped:
            warnings.warn(f"Skipped entity counts: {dict(self.skipped)}", RuntimeWarning,
                          stacklevel=2)
        if self.style_details:
            warnings.warn(f"{len(self.style_details)} graphical property failures; see diagnostics().", RuntimeWarning, stacklevel=2)
        return self.features

    def to_geodataframes(self):
        """Return the extracted entity-type -> GeoDataFrame mapping."""
        if not self._extracted:
            raise ValueError("Run extract_features() first")
        return self.features

    def _selected(self, feature_types):
        frames = self.to_geodataframes()
        if feature_types is None:
            return frames
        if isinstance(feature_types, str):
            feature_types = [feature_types]
        types = dict.fromkeys("TEXT" if str(t).upper() in {"MTEXT", "ATTRIB", "ATTDEF"} else str(t).upper()
                              for t in feature_types)
        return {t: frames[t] for t in types if t in frames}

    def to_geodataframe(self, feature_types=None):
        """Return a merged frame with an additional feature_type column."""
        frames = [frame.assign(feature_type=key) for key, frame in
                  self._selected(feature_types).items() if not frame.empty]
        if not frames:
            return gpd.GeoDataFrame(geometry=[], crs=self.crs)
        return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True),
                                geometry="geometry", crs=self.crs)

    @staticmethod
    def _geometry_family(kind):
        kind = str(kind).upper()
        if kind in {"POINT", "MULTIPOINT"}:
            return "point"
        if kind in {"LINESTRING", "MULTILINESTRING"}:
            return "line"
        if kind in {"POLYGON", "MULTIPOLYGON"}:
            return "polygon"
        raise ValueError(f"Unsupported geometry family for styling: {kind}")

    def _export_frames(self, feature_types=None):
        """Keep entity names, split mixed geometry families for QGIS renderers."""
        for key, frame in self._selected(feature_types).items():
            if frame.empty:
                continue
            families = frame.geometry.geom_type.map(self._geometry_family)
            for family in sorted(set(families)):
                name = key.lower() if families.nunique() == 1 else f"{key.lower()}_{family}"
                yield name, frame.loc[families == family].copy()

    def to_geopackage(self, gpkg_path, feature_types=None, *, overwrite=False,
                      apply_style=False, qml_dir=None, styles=None, style_inserter=None):
        """Export nonempty layers, splitting mixed GIS families when necessary.

        overwrite=True replaces the entire GeoPackage. Export is staged first.
        apply_style=True delegates to Kalden's io.insert_qml_style_into_gpkg.
        Supply qml_dir for external templates; otherwise use Kalden's packaged
        styles. styles maps point/line/polygon/text or exact layer names to QML
        names (with or without .qml). style_inserter supports standalone testing
        with the existing io function injected explicitly.
        """
        target = Path(gpkg_path).expanduser().resolve()
        if target.suffix.lower() != ".gpkg":
            raise ValueError("Output filename must end in .gpkg")
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        if not self._extracted:
            self.extract_features(feature_types)
        frames = dict(self._export_frames(feature_types))
        if not frames:
            raise ValueError("No non-empty features to export")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="kalden-cad-", dir=target.parent) as tmp:
            staged = Path(tmp) / "drawing.gpkg"
            for name, frame in frames.items():
                frame.to_file(staged, layer=name, driver="GPKG", engine="pyogrio", index=False)
            if apply_style:
                self.apply_qml_styles(staged, qml_dir=qml_dir, styles=styles,
                                      layer_names=frames, style_inserter=style_inserter)
                # io.py stores the absolute catalog path. Normalize it to the
                # final destination before the staged file is moved.
                with closing(sqlite3.connect(staged)) as con, con:
                    con.execute("UPDATE layer_styles SET f_table_catalog=?", (str(target),))
            if target.exists() and not overwrite:
                raise FileExistsError(target)
            os.replace(staged, target)
        return target

    @classmethod
    def apply_qml_styles(cls, gpkg_path, *, qml_dir=None, styles=None,
                         layer_names=None, style_inserter=None):
        """One public call, one existing io.py insertion per CAD spatial layer.

        Only layers with a color column are considered. Returns layer -> template.
        No QML is generated here; templates must already exist. Mixed/unknown
        geometry families are rejected; use to_geopackage() to split them first.
        """
        gpkg_path = Path(gpkg_path).expanduser().resolve()
        if not gpkg_path.is_file():
            raise FileNotFoundError(gpkg_path)
        if style_inserter is None:
            from kalden.core.spatial.io import insert_qml_style_into_gpkg
            style_inserter = insert_qml_style_into_gpkg
        mapping = {**cls.QML_STYLES, **(styles or {})}
        selected = set(layer_names) if layer_names is not None else None
        planned = {}
        with closing(sqlite3.connect(gpkg_path)) as con:
            for name, geom in con.execute("SELECT table_name, geometry_type_name FROM gpkg_geometry_columns"):
                if selected is not None and name not in selected:
                    continue
                columns = {r[1] for r in con.execute('PRAGMA table_info("' + name.replace('"', '""') + '")')}
                if not {"color", "entity_type"}.issubset(columns):
                    continue
                family = cls._geometry_family(geom)
                key = "text" if family == "point" and {"text", "height"}.issubset(columns) else family
                template = mapping.get(name, mapping[key])
                planned[name] = template
        if selected is not None and selected.difference(planned):
            raise ValueError(f"No CAD style target for layers: {sorted(selected.difference(planned))}")
        if qml_dir is not None:
            for template in planned.values():
                path = Path(qml_dir) / (template if str(template).endswith(".qml") else f"{template}.qml")
                if not path.is_file():
                    raise FileNotFoundError(path)
        for name, template in planned.items():
            source = {"builtin_style": str(template)} if qml_dir is None else {
                "qml_path": Path(qml_dir) / (template if str(template).endswith(".qml") else f"{template}.qml")}
            if not style_inserter(gpkg_path=gpkg_path, layer_name=name, use_as_default=True, **source):
                raise RuntimeError(f"Style insertion failed for {name}")
        return planned


class DXFFile(CADFile):
    """Compatibility wrapper for the former Kalden DXFFile constructor."""
    def __init__(self, dxf_path, crs=None, **kwargs):
        self.dxf_path = Path(dxf_path)
        super().__init__(dxf_path, crs, **kwargs)


class DWGFile(CADFile):
    """Compatibility wrapper for the earlier standalone DWGFile constructor."""
    def __init__(self, dwg_path, crs=None, **kwargs):
        self.dwg_path = Path(dwg_path)
        super().__init__(dwg_path, crs, **kwargs)


def cad_to_geopackage(path, gpkg_path, crs=None, *, feature_types=None,
                      overwrite=False, apply_style=False, qml_dir=None,
                      styles=None, style_inserter=None, **kwargs):
    """Convenience wrapper; remaining kwargs configure CADFile."""
    drawing = CADFile(path, crs, **kwargs)
    return drawing.to_geopackage(gpkg_path, feature_types, overwrite=overwrite,
                                apply_style=apply_style, qml_dir=qml_dir,
                                styles=styles, style_inserter=style_inserter)


def dwg_to_geopackage(dwg_path, gpkg_path, crs=None, **kwargs):
    return cad_to_geopackage(dwg_path, gpkg_path, crs, **kwargs)
