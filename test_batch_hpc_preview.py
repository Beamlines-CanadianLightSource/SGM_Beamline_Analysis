import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import alignment_utils
import plot_sgm_bsky_data_batch as batch


def find(widget, description):
    if getattr(widget, "description", None) == description:
        return widget
    for child in getattr(widget, "children", ()):
        found = find(child, description)
        if found is not None:
            return found
    return None


class BatchHPCPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.packs = []
        batch.plt.switch_backend("Agg")
        self.addCleanup(batch.plt.close, "all")
        for index in range(2):
            folder = self.root / str(index)
            folder.mkdir()
            spectra = np.zeros((2, 256), dtype=np.uint32)
            spectra[:, 20] = 5
            spectrum_file = folder / "spectrum.dat"
            spectra.tofile(spectrum_file)
            energies = [100., 101., 102.]
            mcc = {}
            for step, energy in enumerate(energies):
                path = folder / f"{step}.csv"
                path.write_text(f"ch1,ch4\n{2 + index * 2 + step},12\n{2 + index * 2 + step},12\n")
                mcc[energy] = str(path)
            self.packs.append({
                "scan_name": f"scan{index}", "sample_name": f"sample{index}",
                "energies": energies, "representative_energy": 101.,
                "x": np.array([0., 1.]), "y": np.array([0., 1.]),
                "sdd_files": {"sdd1": {e: str(spectrum_file) for e in energies}},
                "mcc_files": mcc, "save_dir": str(folder),
            })
        self.calibration = {
            "sdd1": {"gain": 10., "offset": 5.},
            "_metadata": {"scan_used": "calibration scan", "edges_used": ["Al"], "last_updated": "today"},
        }

    def setup_ui(self):
        captured = []
        display = patch("IPython.display.display")
        calibration = patch.object(batch, "load_calibration", return_value=self.calibration)
        mock_display = display.start()
        calibration.start()
        self.addCleanup(display.stop)
        self.addCleanup(calibration.stop)
        batch._batch_hpc_setup(self.packs, None, captured.append)
        return mock_display.call_args.args[0], captured

    def test_spectrum_preview_calibration_choice_and_shared_i0_settings(self):
        ui, captured = self.setup_ui()
        self.assertIn("calibration scan", ui.children[0].children[0].value)
        self.assertIn("loaded sample", ui.children[0].children[0].value)
        self.assertEqual(find(ui, "Spectrum:").options[0][0], "sample0 | scan0 | sdd1")
        self.assertIn("Sample: sample0", ui.children[0].children[3].value)
        self.assertIn("gain = 10", ui.children[0].children[3].value)
        self.assertGreater(len(ui.children[0].children[2].value), 0)
        find(ui, "Apply SDD calibration").value = False
        find(ui, "Waterfall offsets").value = True
        find(ui, "Continue").click()
        self.assertEqual(find(ui, "Scan:").options[1][0], "sample1 | scan1")
        find(ui, "Scan:").value = 1
        find(ui, "Constant").value = True
        find(ui, "Value:").value = 2.
        find(ui, "Apply").click()
        self.assertEqual(len(captured), 1)
        config = captured[0]
        self.assertFalse(config["use_calibration"])
        self.assertTrue(config["apply_waterfall"])
        self.assertTrue(config["i0_settings"]["do_const"])
        self.assertEqual(config["i0_settings"]["const_val"], 2.)
        self.assertIn("+ Constant", config["i0_source_label"])

    def test_window_must_be_valid_for_every_scan(self):
        ui, captured = self.setup_ui()
        find(ui, "Continue").click()
        find(ui, "Window:").value = 5
        find(ui, "Smooth").value = True
        self.assertTrue(find(ui, "Apply").disabled)
        find(ui, "Cancel").click()
        self.assertEqual(captured[0]["i0_settings"], None)

    def test_external_i0_selection_shift_and_apply(self):
        external = self.root / "external.csv"
        external.write_text("Energy,I0,Alternate\n100,1,10\n101,2,20\n102,3,30\n")
        ui, captured = self.setup_ui()
        find(ui, "I0 source:").value = "external"
        find(ui, "Continue").click()
        find(ui, "Folder:").value = str(self.root)
        find(ui, "Files (.csv, .txt):").value = external.name
        find(ui, "Select File").click()
        find(ui, "Intensity:").value = "Energy"
        find(ui, "Preview I0").click()
        self.assertIsNone(find(ui, "Apply"))
        find(ui, "Intensity:").value = "Alternate"
        find(ui, "Preview I0").click()
        find(ui, "Energy shift").value = True
        find(ui, "Shift (eV):").value = 0.5
        find(ui, "Apply").click()
        config = captured[0]
        self.assertFalse(config["use_internal"])
        self.assertIn("[Alternate]", config["i0_source_label"])
        np.testing.assert_array_equal(config["external_xy"][0], [100.5, 101.5, 102.5])
        np.testing.assert_array_equal(config["external_xy"][1], [10., 20., 30.])
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            batch._plot_sgm_bsky_data_batch(self.packs, channel_roi=(20, 20), hpc_config=config)
        norm = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                    if batch.plt.figure(n)._suptitle
                    and batch.plt.figure(n)._suptitle.get_text().startswith("Batch NORMALIZED"))
        np.testing.assert_allclose(norm.axes[0].lines[0].get_ydata(), 10 / np.array([10., 15., 25.]))

    def test_energy_shift_preserves_spectrum_points_and_internal_i0(self):
        pack = self.packs[0]
        for index, energy in enumerate(pack["energies"]):
            spectra = np.zeros((2, 256), dtype=np.uint32)
            spectra[:, 20] = index + 1
            path = self.root / "0" / f"spectrum{index}.dat"
            spectra.tofile(path)
            pack["sdd_files"]["sdd1"][energy] = str(path)

        config = {
            "use_calibration": False, "calib_data": {}, "use_internal": True,
            "external_xy": (None, None), "i0_source_label": "internal",
            "apply_waterfall": False, "i0_settings": None,
        }
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for shift in (0., 1., -0.5, 0.1):
                with self.subTest(shift=shift):
                    batch.plt.close("all")
                    batch._plot_sgm_bsky_data_batch(
                        [pack], channel_roi=(20, 20), energy_shift=shift, hpc_config=config
                    )
                    figures = [batch.plt.figure(n) for n in batch.plt.get_fignums()]
                    raw = next(f for f in figures if f._suptitle
                               and f._suptitle.get_text().startswith("Batch RAW"))
                    norm = next(f for f in figures if f._suptitle
                                and f._suptitle.get_text().startswith("Batch NORMALIZED"))
                    for figure in (raw, norm):
                        for axis in (figure.axes[0], figure.axes[4], figure.axes[5]):
                            np.testing.assert_allclose(axis.lines[0].get_xdata(), np.array([100., 101., 102.]) + shift)
                    np.testing.assert_allclose(raw.axes[0].lines[0].get_ydata(), [2., 4., 6.])
                    np.testing.assert_allclose(raw.axes[4].lines[0].get_ydata(), [2., 3., 4.])
                    np.testing.assert_allclose(raw.axes[5].lines[0].get_ydata(), [12., 12., 12.])
                    np.testing.assert_allclose(norm.axes[0].lines[0].get_ydata(), [1., 4. / 3., 1.5])
                    np.testing.assert_allclose(norm.axes[5].lines[0].get_ydata(), [6., 4., 3.])

    def test_energy_shift_export_matches_external_normalization(self):
        config = {
            "use_calibration": True, "calib_data": self.calibration, "use_internal": False,
            "external_xy": (np.array([100., 101., 102., 103., 104.]),
                            np.array([10., 20., 30., 40., 50.])),
            "i0_source_label": "external", "apply_waterfall": False, "i0_settings": None,
        }
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            batch._plot_sgm_bsky_data_batch(
                [self.packs[0]], channel_roi=(20, 20), energy_shift=1.5, hpc_config=config
            )
            norm = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                        if batch.plt.figure(n)._suptitle
                        and batch.plt.figure(n)._suptitle.get_text().startswith("Batch NORMALIZED"))
            np.testing.assert_allclose(norm.axes[0].lines[0].get_ydata(), 10. / np.array([25., 35., 45.]))
            norm._btn_save_csv._observers.process("clicked", None)
        csv_path = next((self.root / "0").glob("*summary.csv"))
        csv = np.loadtxt(csv_path, delimiter=",", comments="#", encoding="utf-8-sig")
        np.testing.assert_allclose(csv[:, 0], [101.5, 102.5, 103.5])
        np.testing.assert_allclose(csv[:, 1], [100., 101., 102.])
        np.testing.assert_allclose(csv[:, 2], [10., 10., 10.])
        np.testing.assert_allclose(csv[:, 7], 10. / np.array([25., 35., 45.]), atol=1e-6)
        np.testing.assert_allclose(csv[:, 13], [25., 35., 45.])

    def test_notebook_setup_bypasses_desktop_dialogs(self):
        with (
            patch("IPython.get_ipython", return_value=SimpleNamespace(kernel=object())),
            patch("IPython.display.display") as display,
            patch.object(batch, "HAS_GUI", True, create=True),
            patch.object(batch, "show_custom_dialog") as dialog,
            patch("builtins.input") as prompt,
            patch.object(batch, "_plot_sgm_bsky_data_batch") as plot,
        ):
            batch.plot_sgm_bsky_data_batch(self.packs, auto_element_roi=True)
            ui = display.call_args.args[0]
            plot.assert_not_called()
            find(ui, "Continue").click()
            find(ui, "Apply").click()
            plot.assert_called_once()
            self.assertTrue(plot.call_args.args[6])
            self.assertTrue(plot.call_args.kwargs["hpc_config"]["use_internal"])
            dialog.assert_not_called()
            prompt.assert_not_called()

    def test_incomplete_calibration_is_reported_and_cannot_be_applied(self):
        self.packs[0]["sdd_files"]["sdd2"] = dict(self.packs[0]["sdd_files"]["sdd1"])
        ui, captured = self.setup_ui()
        checkbox = find(ui, "Apply SDD calibration")
        self.assertTrue(checkbox.disabled)
        self.assertFalse(checkbox.value)
        self.assertIn("sdd2", ui.children[0].children[0].value)
        self.assertEqual(captured, [])

    def test_shared_i0_values_drive_each_scan_and_export(self):
        ui, captured = self.setup_ui()
        find(ui, "Apply SDD calibration").value = False
        find(ui, "Continue").click()
        find(ui, "Constant").value = True
        find(ui, "Value:").value = 2.
        find(ui, "Apply").click()
        config = captured[0]
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            patch.object(batch, "show_custom_dialog", return_value="ok"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            batch._plot_sgm_bsky_data_batch(
                self.packs, channel_roi=(20, 20), energy_shift=0.1, hpc_config=config
            )
            norm = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                        if batch.plt.figure(n)._suptitle
                        and batch.plt.figure(n)._suptitle.get_text().startswith("Batch NORMALIZED"))
            np.testing.assert_allclose(norm.axes[0].lines[0].get_ydata(), 10 / np.array([4., 5., 6.]))
            np.testing.assert_allclose(norm.axes[0].lines[1].get_ydata(), 10 / np.array([6., 7., 8.]))
            raw = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                       if batch.plt.figure(n)._suptitle
                       and batch.plt.figure(n)._suptitle.get_text().startswith("Batch RAW"))
            xrf = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                       if batch.plt.figure(n).axes
                       and batch.plt.figure(n).axes[0].get_title().startswith("Interactive XRF"))
            np.testing.assert_allclose(xrf.get_size_inches(), [7., 3.15])
            np.testing.assert_allclose(raw.get_size_inches(), [10.5, 9.1])
            np.testing.assert_allclose(norm.get_size_inches(), [10.5, 9.1])
            for figure in (raw, norm):
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                legend = figure.legends[0].get_window_extent(renderer)
                self.assertTrue(all(not legend.overlaps(axis.get_window_extent(renderer))
                                    for axis in figure.axes))
            norm._btn_save_csv._observers.process("clicked", None)
        csvs = list(self.root.glob("**/*summary.csv"))
        self.assertEqual(len(csvs), 2)
        text = csvs[0].read_text(encoding="utf-8-sig")
        self.assertIn("Modified_Au_Mesh_I0 (used for normalization)", text)
        self.assertIn("+ Constant", text)
        csv = np.loadtxt(csvs[0], delimiter=",", comments="#", encoding="utf-8-sig")
        np.testing.assert_allclose(csv[:, 0], [100.1, 101.1, 102.1])
        np.testing.assert_allclose(csv[:, 1], [100., 101., 102.])
        np.testing.assert_allclose(csv[:, 13], [4., 5., 6.])

    def test_hpc_exports_to_matching_preprocessed_folders_without_overwrite(self):
        for index, pack in enumerate(self.packs):
            pack["save_dir"] = str(self.root / "project" / "raw" / "2026-10-30" / f"stack{index}")
        ui, captured = self.setup_ui()
        find(ui, "Apply SDD calibration").value = False
        find(ui, "Continue").click()
        find(ui, "Cancel").click()
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            patch.object(batch, "show_custom_dialog", return_value="ok"),
            patch.object(alignment_utils, "HAS_GUI", False),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            batch._plot_sgm_bsky_data_batch(self.packs, channel_roi=(20, 20), hpc_config=captured[0])
            norm = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                        if batch.plt.figure(n)._suptitle
                        and batch.plt.figure(n)._suptitle.get_text().startswith("Batch NORMALIZED"))
            norm._btn_save_csv._observers.process("clicked", None)
            norm._btn_save_csv._observers.process("clicked", None)
        for index in range(2):
            target = self.root / "project" / "preprocessed" / "2026-10-30" / f"stack{index}"
            files = sorted(target.glob("*summary*.csv"))
            self.assertEqual(len(files), 2)
            self.assertTrue(any(p.stem.endswith("_1") for p in files))
            for path in files:
                self.assertIn(str(path), output.getvalue())
        self.assertFalse((self.root / "project" / "raw").exists())

    def test_unwritable_hpc_destination_reports_failure(self):
        ui, captured = self.setup_ui()
        find(ui, "Continue").click()
        find(ui, "Cancel").click()
        with (
            patch("IPython.get_ipython", return_value=None),
            patch.object(batch.plt, "show"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            batch._plot_sgm_bsky_data_batch(self.packs, channel_roi=(20, 20), hpc_config=captured[0])
        norm = next(batch.plt.figure(n) for n in batch.plt.get_fignums()
                    if batch.plt.figure(n)._suptitle
                    and batch.plt.figure(n)._suptitle.get_text().startswith("Batch NORMALIZED"))
        with (
            patch.object(batch.os, "makedirs", side_effect=PermissionError("read-only")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            norm._btn_save_csv._observers.process("clicked", None)
        self.assertIn("read-only", errors.getvalue())
        self.assertIn("No XANES spectra CSV files were saved", errors.getvalue())

    def test_missing_i0_reports_error_without_starting_plot(self):
        Path(self.packs[0]["mcc_files"][100.]).unlink()
        ui, captured = self.setup_ui()
        find(ui, "Continue").click()
        self.assertIn("unavailable", ui.children[0].children[-1].value)
        self.assertEqual(captured, [])


if __name__ == "__main__":
    unittest.main()
