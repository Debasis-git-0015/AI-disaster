"""Comprehensive test suite for India_Floods_Inventory integration, FastAPI, SQLite, scikit-learn, and Ollama."""

from __future__ import annotations

import sys
import unittest

from fastapi.testclient import TestClient

from backend.ai_engine import DisasterRiskAIEngine
from backend.data_loader import DISASTER_TYPES, DisasterDataset
from backend.server import create_app


class TestDisasterAIEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = DisasterDataset()
        cls.engine = DisasterRiskAIEngine(cls.dataset)

    def test_sqlite_and_pandas_loaded_india_inventory(self) -> None:
        self.assertTrue(self.dataset.db.db_path.exists())
        self.assertEqual(len(self.dataset.locations_df), 14)
        self.assertGreater(len(self.dataset.weather_df), 30000)
        self.assertEqual(len(self.dataset.events_df), 973)
        self.assertEqual(
            self.dataset.locations["LOC-13"].missing_attributes(),
            ["drainage_capacity_index", "shelter_capacity_per_1000"],
        )

    def test_every_applicable_historical_event_out_of_sample(self) -> None:
        """Verify out-of-sample evaluation across ALL 566 applicable 2013-2019 events from India_Floods_Inventory.csv."""
        backtest = self.engine.evaluate_all_historical_events()
        self.assertEqual(backtest["total_historical_events"], 566)
        self.assertEqual(backtest["total_archive_events"], 973)
        self.assertEqual(len(backtest["event_results"]), 566)

        for res in backtest["event_results"]:
            self.assertGreaterEqual(res["composite_risk_score"], 0.0)
            self.assertLessEqual(res["composite_risk_score"], 100.0)
            self.assertIn(res["predicted_tier"], ("Low", "Moderate", "Elevated", "High"))
            self.assertTrue(res["top_driver"])

        self.assertGreaterEqual(backtest["elevated_tier_detection_rate_pct"], 95.0)
        self.assertGreaterEqual(backtest["moderate_plus_detection_rate_pct"], 97.0)
        self.assertGreaterEqual(backtest["roc_auc"], 0.98)

    def test_every_applicable_event_direct_analysis_and_epistemic_notice(self) -> None:
        """Analyze every applicable historical event (566) for schema, guidance, and disclaimer."""
        applicable = self.engine._applicable_events()
        self.assertEqual(len(applicable), 566)
        for evt in applicable:
            res = self.engine.analyze(
                location_id=evt.location_id,
                disaster_type=evt.event_type,
                target_date_str=evt.event_date.isoformat(),
                scenario_id="historical_observed",
                persist_log=False,
            )
            self.assertFalse(res["epistemic_notice"]["is_realtime_forecast"])
            self.assertFalse(res["epistemic_notice"]["is_official_warning"])
            self.assertGreater(len(res["factor_attributions"]), 0)
            self.assertTrue(res["ai_briefing"]["narrative"])

    def test_incomplete_sensor_outage_handling(self) -> None:
        """LOC-13 (West Bengal Sundarbans) during its 2016 sensor outage flags Low confidence."""
        res = self.engine.analyze(
            location_id="LOC-13",
            disaster_type="Flood",
            target_date_str="2016-03-01",
            scenario_id="historical_observed",
        )
        unc = res["uncertainty"]
        self.assertEqual(unc["confidence_level"], "Low")
        self.assertTrue(unc["is_incomplete_or_uncertain"])
        self.assertEqual(unc["window_coverage"]["days_present_7d"], 0)
        rec_ids = {r["id"] for r in res["preparedness_recommendations"]}
        self.assertIn("PREP-DATA-01", rec_ids)

    def test_sparse_station_and_zero_precedent_hazard(self) -> None:
        """LOC-14 (Arunachal sparse station) queried for Cyclone has zero cyclone precedent."""
        res = self.engine.analyze(
            location_id="LOC-14",
            disaster_type="Cyclone",
            target_date_str="2018-06-15",
            scenario_id="historical_observed",
        )
        self.assertEqual(res["historical_evidence"]["count"], 0)
        self.assertNotEqual(res["uncertainty"]["confidence_level"], "High")
        self.assertTrue(
            any("No historical cyclone events" in flag for flag in res["uncertainty"]["uncertainty_flags"])
        )

    def test_geographic_plausibility_guardrail(self) -> None:
        """Inland mountain state Himachal Pradesh should damp cyclonic storm-surge plausibility."""
        res = self.engine.analyze(
            location_id="LOC-05",
            disaster_type="Cyclone",
            target_date_str="2018-10-20",
            scenario_id="cyclone_approach",
        )
        self.assertLess(res["risk_assessment"]["geographic_plausibility_factor"], 0.5)
        self.assertTrue(any("inland" in flag.lower() for flag in res["uncertainty"]["uncertainty_flags"]))

    def test_scenario_stress_test_increases_risk(self) -> None:
        base = self.engine.analyze("LOC-08", "Flood", "2017-05-10", "historical_observed")
        surge = self.engine.analyze("LOC-08", "Flood", "2017-05-10", "heavy_monsoon_surge")
        self.assertGreaterEqual(
            surge["risk_assessment"]["composite_risk_score"],
            base["risk_assessment"]["composite_risk_score"],
        )


class TestFastAPIAndSQLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(warm_caches=True)
        cls.client = TestClient(cls.app)

    def test_health_and_metadata(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        health = resp.json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["locations"], 14)
        self.assertEqual(health["historical_events"], 973)

        meta_resp = self.client.get("/api/metadata")
        self.assertEqual(meta_resp.status_code, 200)
        meta = meta_resp.json()
        self.assertEqual(len(meta["locations"]), 14)
        self.assertEqual(set(meta["disaster_types"]), set(DISASTER_TYPES))

    def test_analyze_persists_to_sqlite_history_and_validates_errors(self) -> None:
        ok_resp = self.client.post(
            "/api/analyze",
            json={
                "location_id": "LOC-01",
                "disaster_type": "Flood",
                "target_date": "2019-08-12",
                "scenario_id": "historical_observed",
            },
        )
        self.assertEqual(ok_resp.status_code, 200)
        payload = ok_resp.json()
        self.assertIn(payload["risk_assessment"]["risk_tier"], ("Elevated", "High"))

        hist_resp = self.client.get("/api/history?limit=5")
        self.assertEqual(hist_resp.status_code, 200)
        runs = hist_resp.json()["runs"]
        self.assertGreaterEqual(len(runs), 1)
        self.assertEqual(runs[0]["location_id"], "LOC-01")

        bad_resp = self.client.post(
            "/api/analyze",
            json={"location_id": "BAD-LOC", "disaster_type": "Flood"},
        )
        self.assertEqual(bad_resp.status_code, 400)

    def test_trained_model_persistence_and_summary(self) -> None:
        engine = self.app.state.engine
        self.assertTrue(engine.model_cache_path.exists())
        summary = engine.get_model_summary()
        self.assertTrue(summary["persisted"])
        self.assertEqual(set(summary["models"].keys()), set(DISASTER_TYPES))

    def test_overview_and_backtest_endpoints(self) -> None:
        ov_resp = self.client.get("/api/overview")
        self.assertEqual(ov_resp.status_code, 200)
        self.assertEqual(len(ov_resp.json()["location_rankings"]), 14)

        bt_resp = self.client.get("/api/backtest")
        self.assertEqual(bt_resp.status_code, 200)
        bt = bt_resp.json()
        self.assertEqual(bt["total_historical_events"], 566)
        self.assertEqual(bt["total_archive_events"], 973)

    def test_live_weather_and_chatbot_endpoints(self) -> None:
        ol_resp = self.client.get("/api/ollama/status?refresh=true")
        self.assertEqual(ol_resp.status_code, 200)
        self.assertIn("available", ol_resp.json())

        wx_resp = self.client.get("/api/weather/live/LOC-01")
        self.assertEqual(wx_resp.status_code, 200)
        wx = wx_resp.json()
        self.assertIn("official_portals", wx)
        self.assertGreaterEqual(len(wx["official_portals"]), 2)

        chat_resp = self.client.post(
            "/api/chat",
            json={
                "message": "Why is the risk this level?",
                "location_id": "LOC-01",
                "disaster_type": "Flood",
                "target_date": "2019-08-12",
            },
        )
        self.assertEqual(chat_resp.status_code, 200)
        chat = chat_resp.json()
        self.assertIn("main reasons", chat["reply"].lower())
        self.assertIn("engine", chat)

    def test_react_spa_served(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("AegisPulse", resp.text)


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
