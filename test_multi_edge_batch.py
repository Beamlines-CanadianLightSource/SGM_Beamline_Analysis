import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import analyze_sgm_bsky_data as single_loader
import analyze_sgm_bsky_data_batch as loader
import multi_edge_batch as multi
import plot_sgm_bsky_data_batch as batch


class MultiEdgeBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.packs = {}
        self.paths = {}
        self.config = {}
        self.external = self.root / "i0.csv"
        self.external.write_text("Energy,I0\n100,10\n101,20\n102,40\n")
        for edge, folder_name in (("C-K", "sample_c_k_stack"), ("O-K", "sample_o_k_stack")):
            folder = self.root / folder_name
            folder.mkdir()
            h5 = folder / "stack_data.h5"
            h5.touch()
            energies = [100., 101., 102.]
            data = np.zeros((2, 256), dtype=np.uint32)
            data[:, 20] = 5
            spectrum = folder / "spectrum.dat"
            data.tofile(spectrum)
            mcc = {}
            for index, energy in enumerate(energies):
                path = folder / f"{index}.csv"
                path.write_text(f"ch1,ch4\n{2 + index},12\n{2 + index},12\n")
                mcc[energy] = str(path)
            self.paths[edge] = str(h5)
            self.packs[str(h5)] = {
                "scan_name": f"scan_{edge}", "sample_name": f"sample_{edge}",
                "h5_file_path": str(h5), "save_dir": str(folder),
                "energies": energies, "representative_energy": 101.,
                "x": np.array([0., 1.]), "y": np.array([0., 1.]),
                "sdd_files": {"sdd1": {e: str(spectrum) for e in energies}},
                "mcc_files": mcc,
            }
            self.config[edge] = {
                "enabled": True,
                "patterns": [os.path.join("**", f"*_{edge[0].lower()}_k_*", "**", "*.h5")],
                "i0": {"source": "internal"},
                "plot": {"channel_roi": [20, 21]},
            }
        self.config["C-K"]["i0"] = {
            "source": "external", "path": str(self.external),
            "energy_column": "Energy", "intensity_column": "I0",
        }
        batch.plt.switch_backend("Agg")
        self.addCleanup(batch.plt.close, "all")

    def preview(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return multi.preview_multi_edge_batches(self.root, self.config)

    def test_preview_assigns_files_reports_unmatched_and_snapshots_settings(self):
        unmatched = self.root / "other.h5"
        unmatched.touch()
        self.config["Disabled"] = {"enabled": False}
        with contextlib.redirect_stdout(io.StringIO()) as output:
            groups = multi.preview_multi_edge_batches(self.root, self.config)
        self.assertEqual(groups["C-K"]["paths"], [self.paths["C-K"]])
        self.assertEqual(groups["O-K"]["paths"], [self.paths["O-K"]])
        self.assertNotIn("Disabled", groups)
        self.assertIn(str(unmatched), output.getvalue())
        self.assertIn("Unassigned HDF5 files: 1", output.getvalue())
        self.config["C-K"]["i0"]["source"] = "internal"
        self.assertEqual(groups["C-K"]["i0"]["source"], "external")

    def test_ambiguous_or_empty_assignment_stops_before_loading(self):
        self.config["O-K"]["patterns"] = self.config["C-K"]["patterns"]
        with self.assertRaisesRegex(ValueError, "matches both"):
            self.preview()
        self.config["O-K"]["patterns"] = ["no_match*.h5"]
        with self.assertRaisesRegex(ValueError, "no HDF5 scans"):
            self.preview()

    def test_two_edges_use_independent_i0_in_plots_and_csv(self):
        groups = self.preview()
        with (
            patch.object(loader, "analyze_sgm_bsky_data", side_effect=lambda path, verbose: self.packs[path]),
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            multi.process_multi_edge_batches(groups)
            figures = [batch.plt.figure(number) for number in batch.plt.get_fignums()]
            normalized = {fig._suptitle.get_text().split("Comparison (")[1].split(")")[0]: fig
                          for fig in figures if fig._suptitle
                          and fig._suptitle.get_text().startswith("Batch NORMALIZED")}
            np.testing.assert_allclose(normalized["C-K"].axes[0].lines[0].get_ydata(), [1., .5, .25])
            np.testing.assert_allclose(normalized["O-K"].axes[0].lines[0].get_ydata(), [5., 10/3, 2.5])
            for fig in normalized.values():
                fig._btn_save_csv._observers.process("clicked", None)
        for edge in ("C-K", "O-K"):
            csv_path = next(Path(self.paths[edge]).parent.glob("*summary.csv"))
            text = csv_path.read_text(encoding="utf-8-sig")
            self.assertIn(f"# Edge: {edge}", text)
            self.assertIn("# Normalization: " + ("External:" if edge == "C-K" else "Au Mesh I0"), text)
            csv = np.loadtxt(csv_path, delimiter=",", comments="#", encoding="utf-8-sig")
            expected = [1., .5, .25] if edge == "C-K" else [5., 10/3, 2.5]
            np.testing.assert_allclose(csv[:, 7], expected, atol=1e-6)

    def test_real_hdf5_loader_and_plotting_across_two_edges(self):
        for path, pack in self.packs.items():
            folder = Path(path).parent
            with h5py.File(path, "w") as handle:
                handle.create_dataset("map_data/energy", data=pack["energies"])
                handle.create_dataset("hexapod_waves/x", data=pack["x"])
                handle.create_dataset("hexapod_waves/y", data=pack["y"])
            for energy in pack["energies"]:
                energy_dir = folder / f"stack_data_{energy:.2f}eV".replace(".", "_")
                energy_dir.mkdir()
                (energy_dir / "mcc.csv").write_bytes(Path(pack["mcc_files"][energy]).read_bytes())
                (energy_dir / "sdd1.out").write_bytes(Path(pack["sdd_files"]["sdd1"][energy]).read_bytes())
        with patch.object(single_loader, "save_last_dir"), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            multi.process_multi_edge_batches(self.preview())
        figures = [batch.plt.figure(number) for number in batch.plt.get_fignums()]
        normalized = [fig for fig in figures if fig._suptitle
                      and fig._suptitle.get_text().startswith("Batch NORMALIZED")]
        self.assertEqual(len(normalized), 2)
        np.testing.assert_allclose(normalized[0].axes[0].lines[0].get_ydata(), [1., .5, .25])
        np.testing.assert_allclose(normalized[1].axes[0].lines[0].get_ydata(), [5., 10/3, 2.5])

    def test_external_missing_or_uncovered_and_invalid_internal_i0_stop_plotting(self):
        groups = self.preview()
        with patch.object(loader, "analyze_sgm_bsky_data", side_effect=lambda path, verbose: self.packs[path]), \
                patch.object(multi, "_plot_sgm_bsky_data_batch") as plot, \
                contextlib.redirect_stdout(io.StringIO()):
            self.external.unlink()
            with self.assertRaises(FileNotFoundError):
                multi.process_multi_edge_batches(groups)
            self.external.write_text("Energy,I0\n100,10\n101,20\n")
            with self.assertRaisesRegex(ValueError, "does not cover"):
                multi.process_multi_edge_batches(groups)
            self.external.write_text("Energy,I0\n100,10\n101,20\n102,40\n")
            Path(self.packs[self.paths["O-K"]]["mcc_files"][100.]).write_text("ch1,ch4\n0,12\n0,12\n")
            with self.assertRaisesRegex(ValueError, "processed I0 must be finite and positive"):
                multi.process_multi_edge_batches(groups)
            plot.assert_not_called()

    def test_invalid_options_and_calibration_are_not_silently_ignored(self):
        self.config["O-K"]["i0"]["smooth_window"] = 4
        with self.assertRaisesRegex(ValueError, "odd integer"):
            self.preview()
        del self.config["O-K"]["i0"]["smooth_window"]
        self.config["O-K"]["plot"] = {"use_calibration": True, "auto_element_roi": True, "element": "O"}
        groups = self.preview()
        with patch.object(loader, "analyze_sgm_bsky_data", side_effect=lambda path, verbose: self.packs[path]), \
                patch.object(multi, "load_calibration", return_value={}), \
                patch.object(multi, "_plot_sgm_bsky_data_batch") as plot, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "missing calibration"):
                multi.process_multi_edge_batches(groups)
            plot.assert_not_called()

    def test_missing_detector_data_is_a_gap_and_empty_map_roi_is_rejected(self):
        groups = self.preview()
        pack = self.packs[self.paths["O-K"]]
        del pack["sdd_files"]["sdd1"][100.]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            config = multi._prepare_edge("O-K", groups["O-K"], [pack])
        self.assertIn(("sdd1", 100.), config["sdd_gaps"][0])
        self.assertIn("using a gap", output.getvalue())
        self.config["O-K"]["plot"]["map_roi"] = [5, 6, 5, 6]
        groups = self.preview()
        with self.assertRaisesRegex(ValueError, "ROI has no pixels"):
            multi._prepare_edge("O-K", groups["O-K"], [pack])

    def test_incomplete_sdd_and_mcc_are_gaps_in_plots_and_csv(self):
        self.config["C-K"]["enabled"] = False
        pack = self.packs[self.paths["O-K"]]
        complete = Path(pack["sdd_files"]["sdd1"][100.])
        short = self.root / "short.dat"
        np.zeros((1, 256), dtype=np.uint32).tofile(short)
        empty = self.root / "empty.dat"
        empty.touch()
        pack["sdd_files"]["sdd1"] = {100.: str(short), 101.: str(empty), 102.: str(complete)}
        pack["sdd_files"]["sdd2"] = {energy: str(complete) for energy in (101., 102.)}
        Path(pack["mcc_files"][101.]).write_text("ch1,ch4\n3,12\n")
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=pack), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            multi.process_multi_edge_batches(self.preview())
            figures = [batch.plt.figure(number) for number in batch.plt.get_fignums()]
            raw = next(fig for fig in figures if fig._suptitle
                       and fig._suptitle.get_text().startswith("Batch RAW"))
            normalized = next(fig for fig in figures if fig._suptitle
                              and fig._suptitle.get_text().startswith("Batch NORMALIZED"))
            np.testing.assert_allclose(raw.axes[0].lines[0].get_ydata(), [np.nan, np.nan, 10.], equal_nan=True)
            np.testing.assert_allclose(raw.axes[1].lines[0].get_ydata(), [np.nan, 10., 10.], equal_nan=True)
            np.testing.assert_allclose(raw.axes[4].lines[0].get_ydata(), [2., np.nan, 4.], equal_nan=True)
            np.testing.assert_allclose(normalized.axes[1].lines[0].get_ydata(), [np.nan, np.nan, 2.5], equal_nan=True)
            normalized._btn_save_csv._observers.process("clicked", None)
        self.assertIn("sdd1 at 100.0 eV", output.getvalue())
        self.assertIn("MCC channel 1 at 101.0 eV", output.getvalue())
        csv_path = next(Path(self.paths["O-K"]).parent.glob("*summary.csv"))
        csv = np.loadtxt(csv_path, delimiter=",", comments="#", encoding="utf-8-sig")
        np.testing.assert_allclose(csv[:, 2], [np.nan, np.nan, 10.], equal_nan=True)
        np.testing.assert_allclose(csv[:, 6], [np.nan, 10., 10.], equal_nan=True)
        np.testing.assert_allclose(csv[:, 8], [np.nan, np.nan, 2.5], equal_nan=True)
        self.assertTrue(np.isnan(csv[1, 11]))

    def test_external_i0_still_normalizes_when_mcc_is_short(self):
        self.config["O-K"]["enabled"] = False
        groups = self.preview()
        pack = self.packs[self.paths["C-K"]]
        Path(pack["mcc_files"][101.]).write_text("ch1,ch4\n3,12\n")
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=pack), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()):
            config = multi._prepare_edge("C-K", groups["C-K"], [pack])
            multi.process_multi_edge_batches(groups)
        self.assertTrue(np.isnan(config["mcc_values"][0][1][1]))
        np.testing.assert_array_equal(config["external_xy"][1], [10., 20., 40.])
        normalized = next(batch.plt.figure(number) for number in batch.plt.get_fignums()
                          if batch.plt.figure(number)._suptitle
                          and batch.plt.figure(number)._suptitle.get_text().startswith("Batch NORMALIZED"))
        np.testing.assert_allclose(normalized.axes[0].lines[0].get_ydata(), [1., .5, .25])
        self.assertTrue(np.isnan(normalized.axes[4].lines[0].get_ydata()[1]))

    def test_smoothing_does_not_interpolate_over_missing_i0(self):
        settings = multi._settings({"source": "internal", "smooth_window": 3}, "Fe")
        x = np.arange(9, dtype=float)
        y = np.array([2., 2., 2., 2., np.nan, 2., 2., 2., 2.])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            result, _ = multi._processed_i0("Fe", x, y, settings, allow_gaps=True)
        self.assertTrue(np.all(np.isnan(result[3:6])))
        self.assertTrue(np.all(np.isfinite(result[[0, 1, 2, 6, 7, 8]])))
        self.assertIn("smoothing expanded I0 gaps", output.getvalue())

    def test_auto_roi_excludes_incomplete_representative_spectra(self):
        self.config["C-K"]["enabled"] = False
        self.config["O-K"]["plot"] = {"use_calibration": True, "auto_element_roi": True, "element": "O"}
        pack = self.packs[self.paths["O-K"]]
        short = self.root / "short.dat"
        np.zeros((1, 256), dtype=np.uint32).tofile(short)
        pack["sdd_files"]["sdd1"][101.] = str(short)
        calibration = {"sdd1": {"gain": 10., "offset": 0.}}
        def fit(reference, **kwargs):
            self.assertNotIn(101., reference["sdd_files"]["sdd1"])
            return {"xrf_roi": [100., 200.]}
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=pack), \
                patch.object(multi, "load_calibration", return_value=calibration), \
                patch.object(batch.elem_roi_utils, "auto_detect_and_fit_stack_roi", side_effect=fit), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()):
            multi.process_multi_edge_batches(self.preview())
        self.assertIn("auto_element_roi_info", pack)

    def test_detector_with_extra_spectra_uses_coordinate_count(self):
        self.config["C-K"]["enabled"] = False
        pack = self.packs[self.paths["O-K"]]
        spectrum = Path(pack["sdd_files"]["sdd1"][100.])
        values = np.zeros((3, 256), dtype=np.uint32)
        values[:, 20] = [5, 5, 100]
        values.tofile(spectrum)
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=pack), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()):
            multi.process_multi_edge_batches(self.preview())
        raw = next(batch.plt.figure(number) for number in batch.plt.get_fignums()
                   if batch.plt.figure(number)._suptitle
                   and batch.plt.figure(number)._suptitle.get_text().startswith("Batch RAW"))
        np.testing.assert_array_equal(raw.axes[0].lines[0].get_ydata(), [10., 10., 10.])

    def test_failed_automatic_roi_stops_instead_of_using_default(self):
        self.config["C-K"]["enabled"] = False
        self.config["O-K"]["plot"] = {"use_calibration": True, "auto_element_roi": True, "element": "O"}
        groups = self.preview()
        calibration = {"sdd1": {"gain": 10., "offset": 0.}}
        with patch.object(loader, "analyze_sgm_bsky_data", side_effect=lambda path, verbose: self.packs[path]), \
                patch.object(multi, "load_calibration", return_value=calibration), \
                patch.object(batch.elem_roi_utils, "auto_detect_and_fit_stack_roi", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Automatic element ROI fitting failed"):
                multi.process_multi_edge_batches(groups)

    def test_energy_roi_must_be_within_every_detector_range(self):
        self.config["C-K"]["enabled"] = False
        self.config["O-K"]["plot"] = {"use_calibration": True, "xrf_roi": [300, 400]}
        calibration = {"sdd1": {"gain": 1., "offset": 0.}}
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=self.packs[self.paths["O-K"]]), \
                patch.object(multi, "load_calibration", return_value=calibration), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "outside the calibrated range"):
                multi.process_multi_edge_batches(self.preview())

    def test_notebook_confirmation_requires_click(self):
        groups = self.preview()
        with patch("IPython.display.display") as display, \
                patch.object(multi, "process_multi_edge_batches") as process:
            multi.confirm_and_process_multi_edge_batches(groups)
            ui = display.call_args.args[0]
            process.assert_not_called()
            ui.children[1].click()
            process.assert_called_once_with(groups)
            self.assertTrue(ui.children[1].disabled)
            self.assertIn("ready", ui.children[0].value)

    def test_notebook_dashboards_are_independent(self):
        groups = self.preview()
        batch.plt.switch_backend("module://ipympl.backend_nbagg")
        with patch.object(loader, "analyze_sgm_bsky_data", side_effect=lambda path, verbose: self.packs[path]), \
                patch("IPython.get_ipython", return_value=SimpleNamespace(
                    kernel=object(), events=SimpleNamespace(
                        register=lambda *args: None, unregister=lambda *args: None))), \
                patch("IPython.display.display") as display, \
                contextlib.redirect_stdout(io.StringIO()):
            multi.process_multi_edge_batches(groups)
            batch.plt.ioff()
        dashboards = [call.args[0] for call in display.call_args_list
                      if call.args and getattr(call.args[0], "children", ())
                      and len(call.args[0].children) == 4]
        self.assertEqual(len(dashboards), 2)
        self.assertIsNot(dashboards[0].children[1], dashboards[1].children[1])
        first_controls = dashboards[0].children[0]
        second_controls = dashboards[1].children[0]
        first_controls.children[0].value = 19
        first_controls.children[2].click()
        self.assertEqual(second_controls.children[0].value, 20)
        self.assertIn("Updated spectra", first_controls.children[3].value)

    def test_shifted_external_coverage_and_internal_modification(self):
        self.config["C-K"]["i0"]["energy_shift"] = 1
        groups = self.preview()
        with self.assertRaisesRegex(ValueError, "does not cover"):
            multi._prepare_edge("C-K", groups["C-K"], [self.packs[self.paths["C-K"]]])
        self.config["C-K"]["plot"]["energy_shift"] = 1
        self.config["O-K"]["i0"]["constant"] = {"operation": "Add", "value": 2}
        groups = self.preview()
        config = multi._prepare_edge("C-K", groups["C-K"], [self.packs[self.paths["C-K"]]])
        np.testing.assert_array_equal(config["external_xy"][0], [101., 102., 103.])
        config = multi._prepare_edge("O-K", groups["O-K"], [self.packs[self.paths["O-K"]]])
        self.assertIn("+ Constant", config["i0_source_label"])
        self.assertEqual(config["i0_settings"]["const_val"], 2)

    def test_loader_strict_mode_fails_instead_of_skipping(self):
        with patch.object(loader, "analyze_sgm_bsky_data", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "No data was loaded"):
                loader.analyze_sgm_bsky_data_batch([self.paths["C-K"]], verbose=False, strict=True)
        with self.assertRaises(FileNotFoundError):
            loader.analyze_sgm_bsky_data_batch([str(self.root / "missing.h5")], verbose=False, strict=True)


if __name__ == "__main__":
    unittest.main()
