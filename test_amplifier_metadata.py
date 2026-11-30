import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np


LOADER_PATH = Path(__file__).resolve().with_name("analyze_sgm_bsky_data.py")
SPEC = importlib.util.spec_from_file_location("test_scan_loader", LOADER_PATH)
loader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loader)


class AmplifierMetadataTests(unittest.TestCase):
    def load_scan(self, attributes):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "scan.h5"
        with h5py.File(path, "w") as f:
            f["map_data/energy"] = [540.0]
            f["hexapod_waves/x"] = [0.0, 1.0, 0.0, 1.0]
            f["hexapod_waves/y"] = [0.0, 0.0, 1.0, 1.0]
            if attributes is not None:
                group = f.create_group("initial_amplifier_settings")
                for key, value in attributes.items():
                    group.attrs[key] = value
        output = io.StringIO()
        with patch.object(loader, "save_last_dir"), contextlib.redirect_stdout(output):
            pack = loader.analyze_sgm_bsky_data(str(path))
        return pack, output.getvalue()

    def test_reads_and_displays_all_initial_amplifier_settings(self):
        attrs = {
            "TEY Amplifier": 7,
            "TEY Amplifier_sensitivity": np.bytes_("200 pA/V"),
            "I0 Amplifier": 5,
            "I0 Amplifier_sensitivity": "50 pA/V",
            "PD Amplifier": 21,
            "PD Amplifier_sensitivity": "10 uA/V",
        }
        pack, summary = self.load_scan(attrs)
        self.assertEqual(pack["initial_amplifier_settings"], {
            "TEY": {"setting": 7, "sensitivity": "200 pA/V"},
            "I0": {"setting": 5, "sensitivity": "50 pA/V"},
            "PD": {"setting": 21, "sensitivity": "10 uA/V"},
        })
        self.assertIn("TEY: 7 (200 pA/V)", summary)
        self.assertIn("I0: 5 (50 pA/V)", summary)
        self.assertIn("PD: 21 (10 uA/V)", summary)

    def test_missing_group_and_partial_fields_are_explicit(self):
        for attrs in (None, {"TEY Amplifier": 0}):
            with self.subTest(attributes=attrs):
                pack, summary = self.load_scan(attrs)
                tey_setting = 0 if attrs else "N/A"
                self.assertEqual(pack["initial_amplifier_settings"], {
                    "TEY": {"setting": tey_setting, "sensitivity": "N/A"},
                    "I0": {"setting": "N/A", "sensitivity": "N/A"},
                    "PD": {"setting": "N/A", "sensitivity": "N/A"},
                })
                self.assertIn(f"TEY: {tey_setting} (N/A)", summary)
                self.assertIn("I0: N/A (N/A)", summary)
                self.assertIn("PD: N/A (N/A)", summary)


if __name__ == "__main__":
    unittest.main()
