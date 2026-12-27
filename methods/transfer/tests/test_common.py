"""CPU configuration and device identity checks; no CUDA access."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from transferbench.common import ROOT, METHODS, load_config, parse_devices, validate_config


class DeviceAndConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/three_transfer.json").read_text())

    def test_auto_and_up_to_eight_physical_devices(self):
        self.assertEqual(parse_devices("auto"), ["auto"])
        self.assertEqual(parse_devices(["auto"]), ["auto"])
        self.assertEqual(parse_devices("0, 2,7"), ["0", "2", "7"])
        self.assertEqual(parse_devices(list(range(8))), [str(i) for i in range(8)])
        uuids = ["GPU-12345678-1234-1234-1234-123456789012", "GPU-abcdef00-1234-1234-1234-123456789012"]
        self.assertEqual(parse_devices(uuids), uuids)

    def test_duplicates_over_eight_mixed_and_logical_devices_rejected(self):
        for value in ("0,0", list(range(9)), "0,GPU-12345678-1234-1234-1234-123456789012",
                      "auto,1", "cuda:0", "-1", "", "00", ["GPU-short"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_devices(value)

    def test_shipped_configuration_is_self_consistent(self):
        self.assertIs(validate_config(self.config), self.config)
        self.assertEqual(tuple(self.config["methods"]), METHODS)
        self.assertEqual(self.config["aro"]["wavlm_layer"], 1)
        self.assertEqual(self.config["wwypf"]["gradient_proxies"], ["small", "medium"])
        self.assertEqual(self.config["wwypf"]["validation_proxy"], "base")

    def test_frozen_settings_and_finite_coefficients_reject_changes(self):
        for section, field, value in ((None, "epsilon", 0.03), (None, "trajectory_budget_seconds", 300),
                                      (None, "precision", "float16"), (None, "tf32", True),
                                      ("aro", "beta", float("nan")), ("aro", "wavlm_layer", 0),
                                      ("time_shuffle", "transforms", 1.5), ("wwypf", "dropout", 1),
                                      ("wwypf", "regularization_weight", -1)):
            changed = copy.deepcopy(self.config)
            (changed if section is None else changed[section])[field] = value
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                validate_config(changed)

    def test_load_resolves_frozen_input_and_model_paths_without_loading_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            mapping = directory / "models.json"
            mapping.write_text(json.dumps({name: f"weights/{name}" for name in ("base", "small", "medium", "large-v3")}))
            path = directory / "config.json"
            path.write_text(json.dumps(self.config))
            config = load_config(path, mapping)
            self.assertEqual(Path(config["manifest"]), ROOT / "data/manifest.json")
            self.assertEqual(Path(config["prepared_inputs"]), ROOT / "data/prepared_inputs.json")
            self.assertEqual(Path(config["model_paths"]["large-v3"]), directory / "weights/large-v3")
            self.assertEqual(len(config["config_file_sha256"]), 64)
            mapping.write_text(json.dumps({"base": "weights/base"}))
            with self.assertRaisesRegex(ValueError, "exactly base/small/medium/large-v3"):
                load_config(path, mapping)


if __name__ == "__main__":
    unittest.main()
