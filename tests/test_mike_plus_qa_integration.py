"""End-to-end regression using the real Kalden reader and a synthetic SQLite model."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import sqlite3
import unittest

from kalden.core.mike.mike_plus import MPlusModel
from kalden.core.mike.mike_plus_qa import (
    CATCH_UNCONNECTED, NODE_LEVEL, PIPE_DIAMETER, RULES, validate_model, validate_topology,
)


def create_model(path):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript('''
        CREATE TABLE m_ScenarioManagementScenario (muid, name, parent, alternatives);
        INSERT INTO m_ScenarioManagementScenario VALUES ('scenario1','Proposed',NULL,'1');
        CREATE TABLE m_ScenarioManagementAlternative (altid, parent);
        INSERT INTO m_ScenarioManagementAlternative VALUES (1,0);
        CREATE TABLE m_ScenarioManagementDeletedRows (AltID, TableName, DeletedMUID);
        CREATE TABLE msm_Node (MUID TEXT, AltID INTEGER, GroundLevel REAL, InvertLevel REAL, Geometry TEXT);
        INSERT INTO msm_Node VALUES ('n1',0,103,100,'POINT (0 0)'),('n2',0,102,99,'POINT (10 0)'),('n3',0,101,98,'POINT (20 0)'),('n2',1,98,99,'POINT (10 0)');
        CREATE TABLE msm_Link (MUID TEXT, AltID INTEGER, FromNodeID TEXT, ToNodeID TEXT, TypeNo INTEGER, Diameter REAL, Length REAL, Enabled INTEGER, Geometry TEXT);
        INSERT INTO msm_Link VALUES ('p1',0,'n1','n2',1,.5,10,1,'LINESTRING(0 0,10 0)'),('p2',0,'n2','n3',1,.5,10,1,'LINESTRING(10 0,20 0)'),('p2',1,'n2','n3',1,.3,10,1,'LINESTRING(10 0,20 0)');
        CREATE TABLE msm_Pump (MUID TEXT, AltID INTEGER, FromNodeID TEXT, ToNodeID TEXT, Geometry TEXT);
        CREATE TABLE msm_Weir (MUID TEXT, AltID INTEGER, FromNodeID TEXT, ToNodeID TEXT, Geometry TEXT);
        CREATE TABLE msm_Catchment (MUID TEXT, AltID INTEGER, Geometry TEXT);
        INSERT INTO msm_Catchment VALUES ('c1',0,'POLYGON((0 0,1 0,1 1,0 0))');
        CREATE TABLE msm_CatchCon (MUID TEXT, AltID INTEGER, CatchID TEXT, TypeNo INTEGER, NodeID TEXT, LinkID TEXT);
        INSERT INTO msm_CatchCon VALUES ('con1',0,'c1',1,'n1',NULL);
        INSERT INTO m_ScenarioManagementDeletedRows VALUES (1,'msm_CatchCon','con1');
        ''')


class TestRealKaldenReader(unittest.TestCase):
    def test_scenario_resolution_single_snapshot_and_geopackage(self):
        import fiona
        import geopandas as gpd
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.sqlite"
            create_model(path)
            initial_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            base = validate_model(path, scenario="Base")
            self.assertTrue(base.passed)
            self.assertEqual(base.source_model, "model.sqlite")
            self.assertEqual(set(base.summary.source_model), {"model.sqlite"})
            self.assertTrue(base.run_at_utc.endswith("+00:00"))
            self.assertTrue(base.issues.empty)
            proposed = validate_model(MPlusModel(path), scenario="Proposed")
            self.assertEqual(set(proposed.issues.rule_id), {NODE_LEVEL, PIPE_DIAMETER, CATCH_UNCONNECTED})
            self.assertEqual(proposed.for_rule(NODE_LEVEL).asset_id.tolist(), ["n2"])
            self.assertEqual(proposed.for_rule(PIPE_DIAMETER).asset_id.tolist(), ["p2"])
            self.assertEqual(proposed.for_rule(CATCH_UNCONNECTED).asset_id.tolist(), ["c1"])
            self.assertFalse(proposed.rule_errors)
            out = Path(tmp) / "qa.gpkg"
            proposed.to_geopackage(out)
            with fiona.open(out, layer="qa_summary") as summary:
                layers = {
                    row.properties["rule_id"]: row.properties["gpkg_layer_name"]
                    for row in summary
                }
            self.assertEqual(layers, {key: rule.gpkg_layer_name for key, rule in RULES.items()})
            self.assertEqual(set(fiona.listlayers(out)), {*layers.values(), "qa_summary"})
            pipes = gpd.read_file(out, layer=layers[PIPE_DIAMETER])
            self.assertEqual(pipes.asset_id.tolist(), ["p2"])
            # The topology wrapper follows the same scenario-resolved frames.
            topology = MPlusModel(path).fetch_topology("Proposed", validate=False)
            topo_report = validate_topology(topology)
            self.assertEqual(set(topo_report.issues.rule_id), set(proposed.issues.rule_id))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), initial_hash)
            with self.assertRaisesRegex(ValueError, "Unknown MIKE\\+ scenario"):
                validate_model(path, scenario="Typo", rules=[NODE_LEVEL])

    def test_sidecars_are_not_removed_or_ignored(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.sqlite"
            create_model(path)
            wal = Path(str(path)+"-wal")
            wal.touch()
            with self.assertRaisesRegex(RuntimeError, "Sidecar files"):
                validate_model(path, rules=[NODE_LEVEL])
            self.assertTrue(wal.exists())


if __name__ == "__main__":
    unittest.main()
