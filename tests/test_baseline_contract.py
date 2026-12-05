"""The baseline contract must carry recorded reference metrics and a fixed bound."""

import unittest

from emora.eval.contract import CONTRACT_PATH, compare_metrics, load_contract


class BaselineContractTests(unittest.TestCase):
    def test_default_tolerance_is_the_same_hardware_profile(self):
        contract = load_contract()
        self.assertEqual(contract.tolerance_profile, "same_hardware")
        self.assertEqual(contract.tolerance, 1e-4)
        self.assertIn("1e-4", contract.tolerance_reason)
        self.assertEqual(contract.tolerance_source, "configs/baseline_contract.json")

    def test_shared_hardware_profile_is_looser_and_explained(self):
        contract = load_contract(profile="shared_hardware_ci")
        self.assertEqual(contract.tolerance, 1e-3)
        self.assertIn("1e-3", contract.tolerance_reason)
        self.assertNotEqual(contract.tolerance, 1e-4)

    def test_reference_metrics_are_the_recorded_validation_run(self):
        contract = load_contract()
        self.assertEqual(
            contract.reference["mlflow_run_id"], "a4e76034035844d2b0d0cb89458b94b2"
        )
        self.assertEqual(contract.reference_metrics, {
            "macro_f1": 0.4629447664,
            "micro_f1": 0.5219874358,
            "subset_accuracy": 0.2178828366,
        })
        self.assertEqual(contract.reference["validation_windows"], 973)

    def test_override_requires_a_reason(self):
        with self.assertRaises(ValueError):
            load_contract(override=5e-3)
        contract = load_contract(override=5e-3, override_reason="diagnostic run")
        self.assertEqual(contract.tolerance_profile, "manual_override")
        self.assertEqual(contract.tolerance_reason, "diagnostic run")

    def test_comparison_is_inclusive_at_the_bound(self):
        measured = {"macro_f1": 0.4629447664 + 1e-4,
                    "micro_f1": 0.5219874358,
                    "subset_accuracy": 0.2178828366}
        passed, results = compare_metrics(measured, load_contract().reference_metrics, 1e-4)
        self.assertTrue(passed)
        self.assertTrue(results["macro_f1"]["within_tolerance"])

    def test_comparison_fails_beyond_the_bound(self):
        measured = {"macro_f1": 0.4629447664 + 2e-4,
                    "micro_f1": 0.5219874358,
                    "subset_accuracy": 0.2178828366}
        passed, results = compare_metrics(measured, load_contract().reference_metrics, 1e-4)
        self.assertFalse(passed)
        self.assertFalse(results["macro_f1"]["within_tolerance"])

    def test_contract_path_exists(self):
        self.assertTrue(CONTRACT_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
