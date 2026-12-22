"""Regression tests: compatible with pytest and unittest discovery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

from kalden.core.mike.mike_plus_qa import (
    NODE_LEVEL, PIPE_SLOPE, PIPE_DIAMETER, TOPO_DISCONNECTED, TOPO_CYCLE, CATCH_UNCONNECTED,
    validate_frames as _validate_frames, validate_model as _validate_model, validate_topology as _validate_topology, list_rules,
)


ORIGINAL_RULES = (NODE_LEVEL, PIPE_SLOPE)
LAYER_NAMES = {rule.rule_id: rule.gpkg_layer_name for rule in list_rules()}


def validate_frames(*args, **kwargs):
    return _validate_frames(*args, rules=ORIGINAL_RULES, **kwargs)

def validate_model(*args, **kwargs):
    return _validate_model(*args, rules=ORIGINAL_RULES, **kwargs)

def validate_topology(*args, **kwargs):
    return _validate_topology(*args, rules=ORIGINAL_RULES, **kwargs)


def fixtures():
    nodes = pd.DataFrame({
        "muid": ["A", "B", "C", "D", "E"],
        "GroundLevel": [103, 99, 99, None, 105],
        "InvertLevel": [100, 99, 101, 98, 96],
    })
    links = pd.DataFrame({
        "MUID": ["positive", "flat", "adverse", "override", "broken", "bad_length", "bad_override", "natural", "skip"],
        "FromNodeID": ["A", "A", "A", "A", "A", "A", "A", "A", "A"],
        "ToNodeID": ["B", "B", "C", "B", "X", "B", "B", "C", "C"],
        "UpLevel": [None, 99, None, 100, 100, None, "oops", None, None],
        "DwLevel": [None, 99, None, 100.2, 99, None, None, None, None],
        "Length": [50, 50, 50, 20, 50, 0, 50, 50, 50],
        "GeometricLength": [100] * 9,
        "Slope_C": [99] * 9,  # Deliberately stale, must be ignored.
        "TypeNo": [1, 1, 1, 1, 1, 1, 1, 6, 1],
    })
    return nodes, links


class TestMPlusQA(unittest.TestCase):
    def test_node_and_link_results(self):
        nodes, links = fixtures()
        result = validate_frames(nodes, links, scenario="Proposed", exclude_link_ids=["skip"])
        summary = result.summary.set_index("rule_id")
        self.assertEqual(summary.loc[NODE_LEVEL, ["total", "pass", "fail", "not_evaluated", "skipped"]].tolist(), [5, 2, 2, 1, 0])
        self.assertEqual(summary.loc[PIPE_SLOPE, ["total", "pass", "fail", "not_evaluated", "skipped"]].tolist(), [9, 1, 3, 3, 2])
        self.assertFalse(result.passed)
        self.assertEqual(set(result.checks.scenario), {"Proposed"})
        self.assertEqual(len(result.issues), 9)
        rows = result.checks.set_index("asset_id")
        self.assertAlmostEqual(rows.loc["positive", "value"], 2.0)
        self.assertEqual(rows.loc["positive", "up_level_source"], "node.InvertLevel")
        self.assertEqual(rows.loc["positive", "length_source"], "Length")
        self.assertAlmostEqual(rows.loc["override", "value"], -1.0)
        self.assertEqual(rows.loc["override", "down_level_source"], "DwLevel")
        self.assertEqual(rows.loc["flat", "status"], "FAIL")
        self.assertEqual(rows.loc["adverse", "status"], "FAIL")
        self.assertIn("Unknown ToNodeID", rows.loc["broken", "message"])
        self.assertIn("Invalid Length", rows.loc["bad_length", "message"])
        self.assertIn("Invalid UpLevel", rows.loc["bad_override", "message"])
        self.assertEqual(rows.loc["natural", "status"], "SKIPPED")

    def test_inherited_ends_and_geometric_length(self):
        nodes, links = fixtures()
        subset = links.iloc[:1].drop(columns=["UpLevel", "DwLevel", "Length"])
        result = validate_frames(nodes.iloc[:2], subset)
        row = result.checks.query('layer == "links"').iloc[0]
        self.assertAlmostEqual(row.value, 1.0)
        self.assertEqual(row.length_source, "GeometricLength")

    def test_infinite_numeric_values_and_blank_overrides(self):
        nodes, links = fixtures()
        nodes.loc[0, "GroundLevel"] = float("inf")
        links.loc[0, "UpLevel"] = " "
        links.loc[0, "DwLevel"] = float("inf")
        report = validate_frames(nodes, links.iloc[:1])
        self.assertEqual(report.checks.set_index("asset_id").loc["A", "status"], "NOT_EVALUATED")
        link = report.for_layer("links").iloc[0]
        self.assertIn("Invalid DwLevel", link.message)
        self.assertEqual(link.up_level_source, "node.InvertLevel")

    def test_missing_schema_and_duplicate_muid(self):
        nodes, links = fixtures()
        missing = validate_frames(nodes.drop(columns="GroundLevel"), links)
        self.assertIn("GroundLevel", missing.rule_errors[NODE_LEVEL])
        self.assertNotIn(PIPE_SLOPE, missing.rule_errors)
        dup = validate_frames(pd.concat([nodes, nodes.iloc[:1]]), links)
        self.assertIn("duplicate MUID", dup.rule_errors[NODE_LEVEL])
        self.assertIn("duplicate MUID", dup.rule_errors[PIPE_SLOPE])
        unknown = validate_frames(nodes, links, exclude_link_ids=["typo"])
        self.assertIn("Unknown excluded", unknown.rule_errors[PIPE_SLOPE])
        ambiguous = validate_frames(nodes.assign(MUID=nodes.muid), links)
        self.assertIn("Ambiguous column", ambiguous.rule_errors[NODE_LEVEL])

    def test_empty_layers_and_passing_report(self):
        nodes, links = fixtures()
        empty = validate_frames(nodes.iloc[:0], links.iloc[:0])
        self.assertFalse(empty.passed)
        self.assertEqual(empty.summary.total.tolist(), [0, 0])
        valid_nodes = nodes.iloc[[0, 1]].copy()
        valid_nodes.loc[1, "GroundLevel"] = 101
        result = validate_frames(valid_nodes, links.iloc[:1])
        self.assertTrue(result.passed)
        self.assertTrue(result.issues.empty)
        self.assertFalse(validate_frames(valid_nodes, links.iloc[:1], exclude_link_ids=["positive"]).passed)

    def test_nonmutation_and_topology_wrapper(self):
        nodes, links = fixtures()
        n, l = nodes.copy(deep=True), links.copy(deep=True)
        topology = SimpleNamespace(nodes=nodes, links=links, scenario="Alternative")
        report = validate_topology(topology)
        self.assertEqual(report.scenario, "Alternative")
        pd.testing.assert_frame_equal(nodes, n)
        pd.testing.assert_frame_equal(links, l)

    def test_model_wrapper_uses_scenario_and_only_two_layers(self):
        nodes, links = fixtures()
        calls = []
        class Model:
            def fetch_spatial_table(self, table, *, scenario, crs):
                calls.append((table, scenario, crs))
                return nodes if table == "msm_Node" else links
        report = validate_model(Model(), scenario="Proposed", crs="EPSG:21781")
        self.assertEqual(report.scenario, "Proposed")
        self.assertEqual(calls, [("msm_Node", "Proposed", "EPSG:21781"), ("msm_Link", "Proposed", "EPSG:21781")])

    def test_csv_export(self):
        nodes, links = fixtures()
        result = validate_frames(nodes, links)
        with TemporaryDirectory() as temp:
            path = Path(temp)
            result.to_csv(path)
            self.assertEqual(len(pd.read_csv(path / "summary.csv")), 2)
            self.assertEqual(len(pd.read_csv(path / "checks.csv")), 14)
            self.assertEqual(len(pd.read_csv(path / "issues.csv")), len(result.issues))
            with self.assertRaisesRegex(ValueError, "Need spatial input"):
                result.to_geopackage(path / "empty.gpkg")
            self.assertFalse((path / "empty.gpkg").exists())
            existing = path / "existing.gpkg"
            existing.write_text("keep")
            with self.assertRaises(FileExistsError):
                result.to_geopackage(existing)
            self.assertEqual(existing.read_text(), "keep")

    def test_geospatial_export_and_length_fallback(self):
        try:
            import geopandas as gpd
            from shapely.geometry import LineString, Point
        except ImportError:
            self.skipTest("GeoPandas/Shapely not installed")
        nodes, links = fixtures()
        n = nodes.iloc[:2].copy()
        l = links.iloc[:2].drop(columns=["Length", "GeometricLength"])
        n = gpd.GeoDataFrame(n, geometry=[Point(0, 0), Point(100, 0)], crs="EPSG:2056")
        l = gpd.GeoDataFrame(l, geometry=[LineString([(0, 0), (100, 0)])] * 2, crs=n.crs)
        report = validate_frames(n, l)
        self.assertAlmostEqual(report.checks.set_index("asset_id").loc["positive", "value"], 1)
        self.assertEqual(report.spatial["links"].asset_id.tolist(), ["flat"])
        self.assertEqual(report.spatial["nodes"].asset_id.tolist(), ["B"])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "issues.gpkg"
            node_layer = LAYER_NAMES[NODE_LEVEL]
            pipe_layer = LAYER_NAMES[PIPE_SLOPE]
            self.assertEqual(report.to_geopackage(path), [node_layer, pipe_layer, "qa_summary"])
            self.assertEqual(gpd.read_file(path, layer=pipe_layer).asset_id.tolist(), ["flat"])
            self.assertEqual(gpd.read_file(path, layer=node_layer).asset_id.tolist(), ["B"])
        invalid = validate_frames(n.to_crs(4326), l.to_crs(4326))
        self.assertEqual(set(invalid.for_layer("links").status), {"NOT_EVALUATED"})


def extended_fixture():
    """Confluence, flow split, disconnected island, pump cycle, self-loop."""
    ids = list("ABCDEFGHIJKL")
    nodes = pd.DataFrame({"MUID": ids, "GroundLevel": [103] * len(ids), "InvertLevel": [100] * len(ids)})
    links = pd.DataFrame([
        ("ab", "A", "B", .5, 1, 1, 0),
        ("cb", "C", "B", .7, 1, 1, 0),
        ("bd", "B", "D", .6, 1, 1, 0),  # reduction vs cb
        ("de", "D", "E", .3, 1, 1, 0),  # split at D: skip
        ("df", "D", "F", .4, 1, 1, 0),
        ("eg", "E", "G", .5, 1, 1, 0),  # larger than de: pass
        ("hi", "H", "I", .6, 1, 1, 0),  # island
        ("jj", "J", "J", .5, 1, 1, 0),  # self loop
        ("gh_disabled", "G", "H", .5, 1, 0, 0),
        ("kl_pressure", "K", "L", .2, 1, 1, 1),
        ("lk_egg", "L", "K", .2, 5, 1, 0),
    ], columns=["MUID", "FromNodeID", "ToNodeID", "Diameter", "TypeNo", "Enabled", "PMApprNo"])
    pumps = pd.DataFrame({"MUID": ["ret"], "FromNodeID": ["F"], "ToNodeID": ["D"], "Enabled": [1]})
    weirs = pd.DataFrame({"MUID": ["island"], "FromNodeID": ["I"], "ToNodeID": ["H"], "Enabled": [1]})
    catches = pd.DataFrame({"MUID": ["node", "pipe", "none", "bad", "disabled", "partial", "unknown", "legacy", "inactive_connection", "chainage"]})
    conns = pd.DataFrame([
        ("node", 1, "A", "nonexistent stale field", 1),
        ("pipe", 2, "nonexistent stale field", "ab", 1),
        ("bad", 1, "missing", None, 1),
        ("disabled", 2, None, "gh_disabled", 1),
        ("partial", 1, "C", None, 1),
        ("partial", 1, "missing", None, 1),
        ("unknown", 9, "C", None, 1),
        ("legacy", None, None, "ab", 1),
        ("inactive_connection", 1, "A", None, 0),
        ("chainage", 3, None, "eg", 1),
    ], columns=["CatchID", "TypeNo", "NodeID", "LinkID", "Enabled"])
    return dict(nodes=nodes, links=links, pumps=pumps, weirs=weirs, catchments=catches, catchment_connections=conns)


class TestExtendedQA(unittest.TestCase):
    def test_rule_registry_and_selection(self):
        self.assertEqual([r.rule_id for r in list_rules()], [NODE_LEVEL, PIPE_SLOPE, PIPE_DIAMETER, TOPO_DISCONNECTED, TOPO_CYCLE, CATCH_UNCONNECTED])
        r = _validate_frames(nodes=extended_fixture()["nodes"], rules=[NODE_LEVEL])
        self.assertEqual(r.selected_rules, (NODE_LEVEL,))
        self.assertEqual(r.summary.rule_id.tolist(), [NODE_LEVEL])
        self.assertTrue(r.passed)
        for selection in ([], ["UNKNOWN"], [NODE_LEVEL, NODE_LEVEL]):
            with self.assertRaises(ValueError):
                _validate_frames(rules=selection)
        with self.assertRaises(TypeError):
            _validate_frames(rules=NODE_LEVEL)

    def test_diameter_confluence_split_pressure_and_disabled(self):
        report = _validate_frames(**extended_fixture(), rules=[PIPE_DIAMETER])
        rows = report.checks.set_index("asset_id")
        self.assertEqual(rows.loc["bd", "status"], "FAIL")
        self.assertAlmostEqual(rows.loc["bd", "value"], -.1)
        self.assertAlmostEqual(rows.loc["bd", "upstream_diameter_m"], .7)
        self.assertEqual(rows.loc["bd", "upstream_ids"], '["ab", "cb"]')
        self.assertEqual(rows.loc["de", "status"], "SKIPPED")
        self.assertEqual(rows.loc["df", "status"], "SKIPPED")
        self.assertEqual(rows.loc["eg", "status"], "PASS")
        self.assertEqual(rows.loc["kl_pressure", "status"], "SKIPPED")
        self.assertEqual(rows.loc["lk_egg", "status"], "SKIPPED")
        self.assertEqual(rows.loc["gh_disabled", "status"], "SKIPPED")
        self.assertEqual(rows.loc["jj", "status"], "SKIPPED")

    def test_unknown_incoming_diameter_and_equal_diameter(self):
        frames = extended_fixture()
        links = frames["links"].copy()
        links.loc[links.MUID == "cb", "Diameter"] = None
        frames["links"] = links
        rows = _validate_frames(**frames, rules=[PIPE_DIAMETER]).checks.set_index("asset_id")
        self.assertEqual(rows.loc["bd", "status"], "NOT_EVALUATED")
        links.loc[links.MUID == "cb", "Diameter"] = .6
        rows = _validate_frames(**frames, rules=[PIPE_DIAMETER]).checks.set_index("asset_id")
        self.assertEqual(rows.loc["bd", "status"], "PASS")
        self.assertEqual(rows.loc["bd", "value"], 0)

    def test_weak_components_and_reference_nodes(self):
        frames = extended_fixture()
        r = _validate_frames(**frames, rules=[TOPO_DISCONNECTED])
        rows = r.checks.set_index("asset_id")
        self.assertEqual(rows.loc["A", "status"], "PASS")
        self.assertEqual(rows.loc["H", "status"], "FAIL")
        self.assertEqual(rows.loc["H", "component_size"], 2)
        self.assertEqual(rows.loc["H", "component_id"], rows.loc["I", "component_id"])
        self.assertEqual(rows.loc["G", "component_size"], 7)
        self.assertEqual(rows.loc["J", "status"], "FAIL")
        anchored = _validate_frames(**frames, rules=[TOPO_DISCONNECTED], reference_node_ids=["A", "H", "K"])
        self.assertEqual(anchored.checks.set_index("asset_id").loc["H", "status"], "PASS")
        self.assertEqual(anchored.checks.set_index("asset_id").loc["J", "status"], "FAIL")
        self.assertIn("Unknown reference", _validate_frames(**frames, rules=[TOPO_DISCONNECTED], reference_node_ids=["X"]).rule_errors[TOPO_DISCONNECTED])

    def test_cycles_pumps_weirs_self_loops_and_not_parallel(self):
        frames = extended_fixture()
        # a parallel link in the same direction is NOT a cycle by itself
        frames["links"] = pd.concat([frames["links"], frames["links"].iloc[:1].assign(MUID="ab_parallel")])
        r = _validate_frames(**frames, rules=[TOPO_CYCLE])
        self.assertEqual(set(r.issues.asset_id), set("DFHIJKL"))
        rows = r.checks.set_index("asset_id")
        self.assertEqual(rows.loc["D", "component_id"], rows.loc["F", "component_id"])
        self.assertEqual(rows.loc["J", "component_size"], 1)
        self.assertEqual(rows.loc["A", "status"], "PASS")

    def test_bad_endpoint_incomplete_and_unconnected_isolate(self):
        data = dict(nodes=pd.DataFrame({"MUID": ["A", "B", "C"]}),
                    links=pd.DataFrame({"MUID": ["ab", "broken", "bad2"], "FromNodeID": ["A", "B", "x"], "ToNodeID": ["B", "missing", "y"]}))
        r = _validate_frames(**data, rules=[TOPO_DISCONNECTED, TOPO_CYCLE])
        self.assertEqual(set(r.summary.outcome), {"INCOMPLETE"})
        self.assertFalse(r.passed)
        self.assertIn("2 active edge(s)", r.rule_notes[TOPO_CYCLE])
        self.assertEqual(r.for_rule(TOPO_DISCONNECTED, issues_only=False).set_index("asset_id").loc["C", "status"], "FAIL")
        self.assertEqual(r.for_rule(TOPO_CYCLE, issues_only=False).set_index("asset_id").loc["B", "status"], "NOT_EVALUATED")

    def test_catchment_node_link_chainage_and_multiple_connections(self):
        r = _validate_frames(**extended_fixture(), rules=[CATCH_UNCONNECTED])
        rows = r.checks.set_index("asset_id")
        for uid in ("node", "pipe", "chainage", "legacy", "partial"):
            self.assertEqual(rows.loc[uid, "status"], "PASS")
        for uid in ("none", "bad", "disabled", "inactive_connection"):
            self.assertEqual(rows.loc[uid, "status"], "FAIL")
        self.assertEqual(rows.loc["unknown", "status"], "NOT_EVALUATED")
        self.assertEqual(rows.loc["partial", "valid_connection_count"], 1)
        self.assertEqual(rows.loc["partial", "invalid_connection_count"], 1)

    def test_rule_exclusions_do_not_remove_graph_edges(self):
        data = extended_fixture()
        r = _validate_frames(**data, rules=[TOPO_CYCLE, TOPO_DISCONNECTED], exclude_ids_by_rule={TOPO_CYCLE: ["F"]})
        cycles = r.for_rule(TOPO_CYCLE, issues_only=False).set_index("asset_id")
        self.assertEqual(cycles.loc["F", "status"], "SKIPPED")
        self.assertEqual(cycles.loc["D", "status"], "FAIL")
        self.assertEqual(r.for_rule(TOPO_DISCONNECTED, issues_only=False).set_index("asset_id").loc["F", "status"], "PASS")

    def test_rule_failure_isolated_and_no_unselected_loading(self):
        data = extended_fixture()
        calls = []
        mapping = {"msm_Node": "nodes", "msm_Link": "links", "msm_Pump": "pumps", "msm_Weir": "weirs", "msm_Catchment": "catchments"}
        class Model:
            def fetch_spatial_table(self, table, **kwargs):
                calls.append(table)
                if table == "msm_Pump":
                    raise ValueError("bad pump table")
                return data[mapping[table]]
            def fetch_table(self, table, **kwargs):
                calls.append(table)
                if table == "msm_Pump":
                    raise ValueError("bad pump table")
                if table == "msm_CatchCon":
                    return data["catchment_connections"]
                return data[mapping[table]]
        r = _validate_model(Model(), rules=[NODE_LEVEL, TOPO_CYCLE, CATCH_UNCONNECTED])
        self.assertEqual(set(calls), set(mapping) | {"msm_CatchCon"})
        self.assertEqual(len(calls), len(set(calls)))
        self.assertIn("bad pump table", r.rule_errors[TOPO_CYCLE])
        self.assertEqual(r.summary.set_index("rule_id").loc[NODE_LEVEL, "outcome"], "PASS")
        self.assertEqual(r.summary.set_index("rule_id").loc[CATCH_UNCONNECTED, "outcome"], "INCOMPLETE")
        calls.clear()
        _validate_model(Model(), rules=[NODE_LEVEL])
        self.assertEqual(calls, ["msm_Node"])

    def test_bad_geometry_does_not_hide_attribute_findings(self):
        class Model:
            def fetch_spatial_table(self, table, **kwargs):
                raise ValueError("bad geometry")
            def fetch_table(self, table, **kwargs):
                return pd.DataFrame({"MUID": ["n"], "GroundLevel": [1], "InvertLevel": [2]})
        report = _validate_model(Model(), rules=[NODE_LEVEL])
        self.assertEqual(report.issues.asset_id.tolist(), ["n"])
        self.assertIn("attribute-only fallback", report.summary.note.iloc[0])
        self.assertEqual(report.summary.unlocated_issues.iloc[0], 1)
        self.assertTrue(report.spatial_by_rule[NODE_LEVEL].geometry.isna().all())

    def test_empty_and_null_geometry_layers_summary_and_atomic_overwrite(self):
        import fiona
        import geopandas as gpd
        from shapely.geometry import Point, LineString, Polygon
        frames = extended_fixture()
        frames["nodes"] = gpd.GeoDataFrame(frames["nodes"], geometry=[Point(i, 0) for i in range(12)], crs=2056)
        frames["links"] = gpd.GeoDataFrame(frames["links"], geometry=[LineString([(0, 0), (1, 1)])] * len(frames["links"]), crs=2056)
        frames["catchments"] = gpd.GeoDataFrame(frames["catchments"], geometry=[None] + [Polygon([(0, 0), (0, 1), (1, 1)])] * 9, crs=2056)
        # A finding without geometry must still appear in the exported layer.
        frames["catchments"].loc[frames["catchments"].MUID == "none", "geometry"] = None
        rules = [NODE_LEVEL, PIPE_SLOPE, PIPE_DIAMETER, CATCH_UNCONNECTED]
        r = _validate_frames(**frames, rules=rules)
        with TemporaryDirectory() as temp:
            out = Path(temp) / "qa.gpkg"
            self.assertEqual(r.to_geopackage(out), [LAYER_NAMES[key] for key in rules] + ["qa_summary"])
            with fiona.open(out, layer=LAYER_NAMES[NODE_LEVEL]) as layer:
                self.assertEqual(len(layer), 0)
                self.assertEqual(layer.schema["geometry"], "Point")
            catch = gpd.read_file(out, layer=LAYER_NAMES[CATCH_UNCONNECTED])
            self.assertEqual(catch.loc[catch.asset_id == "none", "geometry"].tolist(), [None])
            with fiona.open(out, layer="qa_summary") as layer:
                rows = {feature.properties["rule_id"]: dict(feature.properties) for feature in layer}
                self.assertEqual(rows[NODE_LEVEL]["outcome"], "PASS")
                self.assertEqual(rows[CATCH_UNCONNECTED]["unlocated_issues"], 1)
            old = out.read_bytes()
            with self.assertRaises(FileExistsError):
                r.to_geopackage(out)
            self.assertEqual(out.read_bytes(), old)
            # A simulated layer-write failure must not replace the existing report.
            from unittest.mock import patch
            with patch("kalden.core.mike.mike_plus_qa._write_rule_layer", side_effect=RuntimeError("simulated")):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    r.to_geopackage(out, overwrite=True)
            self.assertEqual(out.read_bytes(), old)
            marker = Path(str(out) + "-wal")
            marker.touch()
            with self.assertRaisesRegex(RuntimeError, "Destination appears active"):
                r.to_geopackage(out, overwrite=True)
            self.assertTrue(marker.exists())
            self.assertEqual(out.read_bytes(), old)
            marker.unlink()
            clean = _validate_frames(nodes=frames["nodes"], rules=[NODE_LEVEL])
            clean.to_geopackage(out, overwrite=True)
            self.assertEqual(set(fiona.listlayers(out)), {LAYER_NAMES[NODE_LEVEL], "qa_summary"})

    def test_error_rule_still_exports_empty_layer(self):
        import fiona
        import geopandas as gpd
        from shapely.geometry import Point
        nodes = gpd.GeoDataFrame({"MUID": ["A"]}, geometry=[Point(0, 0)], crs=2056)
        r = _validate_frames(nodes=nodes, rules=[NODE_LEVEL, CATCH_UNCONNECTED])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "qa.gpkg"
            r.to_geopackage(path)
            self.assertEqual(
                set(fiona.listlayers(path)),
                {LAYER_NAMES[NODE_LEVEL], LAYER_NAMES[CATCH_UNCONNECTED], "qa_summary"},
            )
            with fiona.open(path, layer="qa_summary") as layer:
                self.assertEqual({f.properties["outcome"] for f in layer}, {"ERROR"})


if __name__ == "__main__":
    unittest.main()
