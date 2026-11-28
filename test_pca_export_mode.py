import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
import ipywidgets as widgets
import numpy as np

import cluster_xanes_analysis as clustering
import pca_xanes_analysis as pca
import plot_sgm_bsky_data as plotting
import save_pymca_stack_h5 as exporter


def find(widget, description):
    if getattr(widget, "description", None) == description:
        return widget
    for child in getattr(widget, "children", ()):
        match = find(child, description)
        if match is not None:
            return match
    return None


class PCAExportModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.energies = [100., 101., 102.]
        self.i0 = np.array([2., 4., 8.])
        self.pack = {
            "h5_file_path": str(self.root / "scan.h5"), "save_dir": str(self.root),
            "scan_name": "scan", "energies": self.energies,
            "x": np.array([0., 1., 2., 0., 1., 2.]),
            "y": np.array([0., 0., 0., 1., 1., 1.]),
            "sdd_files": {"sdd1": {}, "sdd2": {}},
            "ext_i0_values": self.i0.copy(), "i0_source": "External: standard.csv (modified)",
            "i0_const_offset": 2., "i0_const_op": "Multiply",
            "i0_calib_enabled": True, "i0_energy_shift": 1.25,
            "selected_detectors": ["sdd2"],
        }
        self.raw = {}
        for det_index, det in enumerate(self.pack["sdd_files"], start=1):
            grids = []
            for energy_index, energy in enumerate(self.energies, start=1):
                counts = np.arange(1, 7, dtype=np.uint32) * det_index * energy_index
                spectra = np.zeros((6, 256), dtype=np.uint32)
                spectra[:, 4] = counts
                spectra[:, 5] = counts * 2
                path = self.root / f"{det}_{energy}.dat"
                spectra.tofile(path)
                self.pack["sdd_files"][det][energy] = str(path)
                grids.append(np.flipud((counts * 3).reshape(2, 3)))
            self.raw[det] = np.stack(grids, axis=2)
        self.headless = patch.object(exporter, "HAS_GUI", False)
        self.headless.start()
        self.addCleanup(self.headless.stop)
        safe_paths = patch("alignment_utils.HAS_GUI", False)
        safe_paths.start()
        self.addCleanup(safe_paths.stop)
        dialog = patch.object(exporter, "safe_filedialog_call", return_value=None)
        dialog.start()
        self.addCleanup(dialog.stop)

    def test_default_normalized_and_raw_export_have_correct_values_and_metadata(self):
        normalized = exporter.save_pymca_stack_h5(self.pack, channel_roi=(4, 5))
        raw = exporter.save_pymca_stack_h5(self.pack, channel_roi=(4, 5), normalize=False)
        self.assertEqual(Path(normalized).name, "scan_PCA-CA.h5")
        self.assertEqual(Path(raw).name, "scan_Raw_PCA-CA.h5")
        for path, is_normalized in ((normalized, True), (raw, False)):
            with h5py.File(path, "r") as handle:
                meas = handle["entry/measurement"]
                for det in self.raw:
                    expected = self.raw[det] / self.i0 if is_normalized else self.raw[det]
                    np.testing.assert_allclose(meas[det][()], expected)
                np.testing.assert_allclose(meas["sum"][()], meas["sdd1"][()] + meas["sdd2"][()])
                np.testing.assert_allclose(meas["average"][()], meas["sum"][()] / 2.)
                np.testing.assert_array_equal(meas["selected_average"][()], meas["sdd2"][()])
                np.testing.assert_allclose(meas["energy"][()], np.array(self.energies) + 1.25)
                for group in (meas, handle["stack_metadata"]):
                    self.assertEqual(group.attrs["normalized"], "Yes" if is_normalized else "No")
                    self.assertEqual(group.attrs["xanes_export_mode"], "normalized" if is_normalized else "raw")
                if is_normalized:
                    np.testing.assert_array_equal(meas["i0"][()], self.i0)
                    self.assertIn("External:", meas.attrs["i0_source"])
                else:
                    self.assertEqual(meas.attrs["i0_source"], "None")
                    self.assertNotIn("i0_constant_offset", meas.attrs)
        self.assertEqual(pca.get_i0_info(raw), ("No (Raw Intensity)", "None"))
        self.assertEqual(clustering.get_h5_metadata(raw)["normalized"], "No")
        np.testing.assert_array_equal(self.pack["ext_i0_values"], self.i0)
        self.assertEqual(self.pack["i0_source"], "External: standard.csv (modified)")
        before = Path(raw).read_bytes()
        another = exporter.save_pymca_stack_h5(self.pack, channel_roi=(4, 5), normalize=False)
        self.assertNotEqual(another, raw)
        self.assertEqual(Path(raw).read_bytes(), before)

    def test_raw_export_preserves_roll_trim_and_calibrated_detector_roi_without_loading_i0(self):
        self.pack.update(roll_shift=1, x_trim=0.5, use_sdd_calib=True, energy_roi=(30., 50.))
        self.pack["sdd_calib_data"] = {}
        with (
            patch.object(exporter, "load_external_i0") as load_i0,
            patch("sdd_calibration_utils.get_calibrated_bounds", return_value=(4, 6)),
        ):
            path = exporter.save_pymca_stack_h5(
                self.pack, output_path=str(self.root / "raw_trimmed.h5"),
                map_roi=(0., 2., 0., 1.), external_i0_path="missing.csv", normalize=False,
            )
            load_i0.assert_not_called()
        with h5py.File(path, "r") as handle:
            for det, raw in self.raw.items():
                unflipped = np.flip(raw, axis=0).reshape(6, 3)
                expected = np.flipud(np.roll(unflipped, 1, axis=0)[[1, 4]].reshape(2, 1, 3))
                np.testing.assert_array_equal(handle[f"entry/measurement/{det}"][()], expected)
            self.assertEqual(handle["entry/measurement/sdd1"].shape, (2, 1, 3))

    def test_normalized_requires_i0_but_raw_export_does_not(self):
        self.pack.pop("ext_i0_values")
        self.pack["mcc_data"] = {}
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            path = exporter.save_pymca_stack_h5(
                self.pack, output_path=str(self.root / "not_saved.h5"), channel_roi=(4, 5),
            )
        self.assertIsNone(path)
        self.assertFalse((self.root / "not_saved.h5").exists())
        self.assertIn("I0", error.getvalue())
        self.assertIn("raw", error.getvalue().lower())
        self.assertIsNotNone(exporter.save_pymca_stack_h5(
            self.pack, output_path=str(self.root / "raw_no_i0.h5"), channel_roi=(4, 5), normalize=False,
        ))

    def test_internal_i0_supports_analyzed_tables_and_dashboard_maps(self):
        self.pack.pop("ext_i0_values")
        self.pack["i0_calib_enabled"] = False
        self.pack["mcc_channel_names"] = ["ch1", "ch4"]
        for use_maps in (False, True):
            with self.subTest(dashboard_maps=use_maps):
                if use_maps:
                    self.pack["mcc_data"] = {"mcc1": self.i0.copy()}
                    self.pack["mcc_maps"] = {"mcc1": np.repeat(self.i0[:, None], 6, axis=1)}
                else:
                    self.pack["mcc_data"] = {
                        energy: np.column_stack((np.full(6, i0), np.ones(6)))
                        for energy, i0 in zip(self.energies, self.i0)
                    }
                path = exporter.save_pymca_stack_h5(
                    self.pack, output_path=str(self.root / f"internal_{use_maps}.h5"), channel_roi=(4, 5),
                )
                with h5py.File(path, "r") as handle:
                    np.testing.assert_allclose(handle["entry/measurement/sdd1"][()], self.raw["sdd1"] / self.i0)
                    self.assertIn("Internal", handle["entry/measurement"].attrs["i0_source"])


class PCAExportChoiceTests(unittest.TestCase):
    def setUp(self):
        plotting.plt.switch_backend("Agg")
        self.addCleanup(plotting.plt.close, "all")
        self.sync = SimpleNamespace(
            current_roi=None, current_poly=None, mode="rect", status_widget=widgets.Label(),
            ipfy_mode=False, use_sdd_calib=False, energy_roi=(1470., 1500.),
        )
        self.pack = {"ext_i0_values": np.array([2., 4.]), "i0_source": "External: test.csv"}
        self.summary = plotting.SummaryDashboard(self.sync, {"path_pack": self.pack, "channel_roi": (4, 5)})

    def test_notebook_choice_defaults_to_normalized_and_cancel_does_not_export(self):
        with (
            patch.object(plotting, "HAS_GUI", False),
            patch.object(exporter, "save_pymca_stack_h5") as save,
        ):
            self.summary.save_pymca_stack_call(None)
            self.assertTrue(find(self.summary.pca_export_panel, "Data:").value)
            save.assert_not_called()
            find(self.summary.pca_export_panel, "Cancel").click()
            save.assert_not_called()
        self.assertEqual(self.summary.pca_export_panel.children, ())
        self.assertEqual(self.pack["i0_source"], "External: test.csv")

    def test_notebook_and_desktop_choices_forward_mode_and_update_saved_stack(self):
        for desktop in ((False, True) if plotting.HAS_TK else (False,)):
            for normalize in (False, True):
                with self.subTest(desktop=desktop, normalize=normalize):
                    ip = SimpleNamespace(user_ns={})
                    with (
                        patch.object(plotting, "HAS_GUI", desktop),
                        patch.object(plotting, "get_tk_root", return_value=Mock()),
                        patch.object(plotting, "messagebox", SimpleNamespace(askyesnocancel=Mock(return_value=normalize))),
                        patch.object(exporter, "save_pymca_stack_h5", return_value="saved.h5") as save,
                        patch("IPython.get_ipython", return_value=ip),
                    ):
                        self.summary.save_pymca_stack_call(None)
                        if not desktop:
                            find(self.summary.pca_export_panel, "Data:").value = normalize
                            find(self.summary.pca_export_panel, "Save PCA/CA").click()
                        self.assertEqual(save.call_args.kwargs["normalize"], normalize)
                        self.assertIsNone(self.pack["energy_roi"])
                        self.assertEqual(ip.user_ns["saved_pymca_stack"], "saved.h5")
                    np.testing.assert_array_equal(self.pack["ext_i0_values"], [2., 4.])
                    self.assertEqual(self.pack["i0_source"], "External: test.csv")


if __name__ == "__main__":
    unittest.main()
