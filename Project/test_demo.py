"""Checks for the frozen classifier, SHAP explanations, and local LLM contract."""

import unittest
from unittest.mock import patch

from demo_predictor import explain, model_assets, predict, training_guidance, schema


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.metadata = model_assets()[1]

    def test_presets_and_additive_shap(self):
        for label, values in self.metadata["presets"].items():
            with self.subTest(label=label):
                result = predict(values)
                self.assertEqual(result["prediction"], label)
                self.assertEqual(len(result["factors"]), 6)
                self.assertAlmostEqual(sum(f["shap"] for f in result["factors"]) + result["base_value"],
                                       result["raw_margin"], places=5)
                self.assertEqual(result["probability"] >= result["cutoff"], label == "High Risk")
        self.assertAlmostEqual(predict(self.metadata["presets"]["Low Risk"])["probability"], 0.060009015, places=6)
        self.assertAlmostEqual(predict(self.metadata["presets"]["High Risk"])["probability"], 0.800612359, places=6)

    def test_invalid_values(self):
        valid = self.metadata["presets"]["Low Risk"]
        for invalid in (None, {}, valid | {"unknown": 1}, valid | {"recovery_score": None},
                        valid | {"recovery_score": True}, valid | {"recovery_score": float("nan")},
                        valid | {"recovery_score": float("inf")}, valid | {"recovery_score": 1000}):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                predict(invalid)

    def test_score_scale_boundaries_are_not_study_extremes(self):
        valid = self.metadata["presets"]["Low Risk"]
        for name, maximum in {"recovery_score": 100, "sleep_quality": 10,
                              "stress_level": 1, "hydration_level": 100}.items():
            for value in [0, maximum]:
                with self.subTest(feature=name, value=value):
                    result = predict(valid | {name: value})
                    self.assertGreaterEqual(result["probability"], 0)
                    self.assertLessEqual(result["probability"], 1)
            for value in [-0.01, maximum + 0.01]:
                with self.subTest(feature=name, value=value), self.assertRaises(ValueError):
                    predict(valid | {name: value})
        for name in ["fatigue_index", "training_load"]:
            predict(valid | {name: 10000})
            with self.assertRaises(ValueError):
                predict(valid | {name: -1})
        with self.assertRaises(ValueError):
            predict(valid | {"training_load": 1e100})
        self.assertIn("hydration_level", predict(valid | {"hydration_level": 0})["outside_study_range"])

    def test_schema_exposes_score_scales(self):
        with patch("demo_predictor.llm_status", return_value={"ready": False}):
            fields = {f["name"]: f for f in schema()["fields"]}
        self.assertEqual(fields["hydration_level"]["minimum"], 0)
        self.assertEqual(fields["stress_level"]["maximum"], 1)
        self.assertIsNone(fields["training_load"]["maximum"])
        self.assertIsNone(fields["fatigue_index"]["maximum"])
        self.assertGreater(fields["hydration_level"]["observed_minimum"], 0)

    def test_llm_receives_server_computed_facts(self):
        values = self.metadata["presets"]["High Risk"]
        with patch("demo_predictor.ollama_request", return_value={"message": {"content": "Test explanation"}}) as call:
            result = explain(values)
        self.assertEqual(result["text"], "Test explanation")
        path, payload = call.call_args.args
        self.assertEqual(path, "/api/chat")
        self.assertFalse(payload["stream"])
        facts = payload["messages"][1]["content"]
        self.assertIn("Your lower recovery score (27.01)", facts)
        self.assertIn("biggest factor pushing this estimate up", facts)
        self.assertIn("fatigue index (123.54) also adds", facts)
        self.assertIn("more recovery time", facts)
        self.assertEqual(result["suggestions"][0]["feature"], "recovery_score")

    def test_low_risk_prompt_preserves_protective_factor(self):
        values = self.metadata["presets"]["Low Risk"]
        with patch("demo_predictor.ollama_request", return_value={"message": {"content": "Test explanation"}}) as call:
            explain(values)
        facts = call.call_args.args[1]["messages"][1]["content"]
        self.assertIn("higher recovery score (57.84)", facts)
        self.assertIn("helping keep this estimate lower", facts)
        self.assertNotIn("more recovery time before", facts)

    def test_guidance_avoids_counterintuitive_health_actions(self):
        result = predict(self.metadata["presets"]["Low Risk"])
        # This example has positive hydration/stress SHAP contributions even
        # though hydration is above, and stress below, the study's median.
        self.assertEqual(training_guidance(result)[0]["feature"], None)
        high = training_guidance(predict(self.metadata["presets"]["High Risk"]))
        self.assertEqual([s["feature"] for s in high], ["recovery_score", "fatigue_index"])

    def test_unavailable_llm_keeps_prediction_available(self):
        values = self.metadata["presets"]["Low Risk"]
        with patch("demo_predictor.ollama_request", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "Local LLM unavailable"):
                explain(values)
        self.assertEqual(predict(values)["prediction"], "Low Risk")


if __name__ == "__main__":
    unittest.main()
