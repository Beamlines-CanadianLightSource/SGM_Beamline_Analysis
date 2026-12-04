import unittest
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import plot_sgm_bsky_data as plotting


def find(widget, description):
    if getattr(widget, "description", None) == description:
        return widget
    for child in getattr(widget, "children", ()):
        result = find(child, description)
        if result is not None:
            return result
    return None


class I0NotebookPreviewTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(15, dtype=float)
        self.y = np.array([4., 7., 2., 8., 1., 9., 3., 10., 2., 8., 1., 7., 3., 9., 4.])
        self.finish = Mock()

    def preview(self, external=False):
        return plotting._i0_preview_widget(
            self.x, self.y, "Test I0", external, self.finish
        )

    def test_smoothing_updates_overlaid_preview_and_apply_returns_processed_data(self):
        ui = self.preview()
        image = next(child for child in ui.children if isinstance(child, plotting.widgets.Image))
        original_png = bytes(image.value)
        find(ui, "Smooth").value = True
        self.assertNotEqual(bytes(image.value), original_png)
        self.finish.assert_not_called()
        find(ui, "Apply").click()
        actual = self.finish.call_args.args[0]
        np.testing.assert_allclose(actual[0], plotting.savgol_filter(self.y, 11, 2))
        self.assertIn("Smoothed w=11", actual[1])

    def test_cancel_uses_unmodified_curve_without_applying_settings(self):
        ui = self.preview()
        find(ui, "Smooth").value = True
        find(ui, "Cancel").click()
        result = self.finish.call_args.args[0]
        np.testing.assert_array_equal(result[0], self.y)
        self.assertEqual(result[1:], ("", 0.0, "Add", False, 0.0))

    def test_validation_blocks_bad_window_and_division_by_zero(self):
        ui = self.preview()
        find(ui, "Window:").value = 4
        find(ui, "Smooth").value = True
        self.assertTrue(find(ui, "Apply").disabled)
        find(ui, "Window:").value = 5
        self.assertFalse(find(ui, "Apply").disabled)
        find(ui, "Constant").value = True
        find(ui, "Operation:").value = "Divide"
        self.assertTrue(find(ui, "Apply").disabled)
        find(ui, "Value:").value = 2.
        self.assertFalse(find(ui, "Apply").disabled)
        find(ui, "Operation:").value = "Multiply"
        find(ui, "Value:").value = 0.
        self.assertTrue(find(ui, "Apply").disabled)

    def test_failed_optical_density_cannot_be_applied(self):
        with patch.object(plotting, "HAS_SF", True), patch.object(plotting, "sf", return_value=None):
            ui = self.preview()
            find(ui, "Divide by OD").value = True
            self.assertTrue(find(ui, "Apply").disabled)
            find(ui, "Apply").click()
            self.finish.assert_not_called()
            find(ui, "Cancel").click()
            np.testing.assert_array_equal(self.finish.call_args.args[0][0], self.y)

    def test_optical_density_adds_a_separate_curve_without_hiding_either_i0(self):
        od = np.linspace(1., 3., len(self.x))
        figures = []
        figure_type = plotting.Figure

        def capture_figure(*args, **kwargs):
            fig = figure_type(*args, **kwargs)
            figures.append(fig)
            return fig

        with patch.object(plotting, "HAS_SF", True), \
             patch.object(plotting, "sf", return_value=od), \
             patch.object(plotting, "Figure", side_effect=capture_figure):
            ui = self.preview()
            self.assertEqual(len(figures[-1].axes), 1)
            find(ui, "Auto-scale OD").value = False
            find(ui, "Divide by OD").value = True
            comparison, od_plot = figures[-1].axes
            original, modified = comparison.lines
            np.testing.assert_array_equal(original.get_ydata(), self.y)
            np.testing.assert_allclose(modified.get_ydata(), self.y / od)
            np.testing.assert_array_equal(od_plot.lines[0].get_xdata(), self.x)
            np.testing.assert_array_equal(od_plot.lines[0].get_ydata(), od)
            self.assertEqual(od_plot.lines[0].get_label(), "OD (BN)")
            find(ui, "Divide by OD").value = False
            self.assertEqual(len(figures[-1].axes), 1)
            self.assertEqual(len(figures[-1].axes[0].lines), 1)

    def test_notebook_import_paths_prefer_beamline_folder(self):
        project = Path(__file__).resolve().parent
        for folder in (project, project.parent):
            for name in ("SGM_BSky_Data_Analysis.ipynb", "SGM_BSky_Data_Analysis-batch.ipynb",
                         "SGM_BSky_Data_Analysis-4quad.ipynb"):
                with self.subTest(notebook=folder / name):
                    notebook = json.loads((folder / name).read_text(encoding="utf-8"))
                    source = next("".join(cell["source"]) for cell in notebook["cells"]
                                  if "candidate_dirs = [" in "".join(cell.get("source", [])))
                    start = source.index("candidate_dirs = [")
                    end = source.index("\n\n", start)
                    for initial_paths in ([], [str(project), str(project.parent)]):
                        with patch.object(sys, "path", initial_paths.copy()), \
                             patch.object(os, "getcwd", return_value=str(project.parent)):
                            exec(source[start:end], {"sys": sys, "os": os})
                            self.assertEqual(sys.path[0], str(project))

    def test_short_scan_rows_preserve_available_values_and_normalization(self):
        backend = plotting.plt.get_backend()
        self.addCleanup(plotting.plt.switch_backend, backend)
        plotting.plt.switch_backend("module://ipympl.backend_nbagg")
        self.addCleanup(plotting.plt.close, "all")
        x, y = np.meshgrid(np.linspace(0, 0.2, 3), np.linspace(0, 0.2, 3))
        with tempfile.TemporaryDirectory() as folder:
            spectra = {}
            mcc = {}
            for energy, count, value in ((100., 9, 100), (101., 7, 200)):
                spec = np.zeros((count, 256), dtype=np.uint32)
                spec[:, 0] = value
                spectra[energy] = str(Path(folder) / f"sdd_{energy}.bin")
                spec.tofile(spectra[energy])
                mcc[energy] = str(Path(folder) / f"mcc_{energy}.csv")
                Path(mcc[energy]).write_text(
                    "ch1,ch4\n" + "".join(f"{i},{i * 2}\n" for i in range(1, count + 1)),
                    encoding="utf-8",
                )
            pack = {
                "scan_name": "short scan", "sample_name": "short scan", "save_dir": folder,
                "energies": [100., 101.], "x": x.ravel(), "y": y.ravel(),
                "sdd_files": {"sdd1": spectra}, "mcc_files": mcc,
            }
            with patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                 patch.object(plotting, "display") as display, \
                 patch.object(plotting.sdd_calib, "load_calibration", return_value=None):
                plotting.plot_sgm_bsky_data(
                    pack, as_scatter_plot=True, channel_roi=(0, 0),
                    mcc_channels=[1, 4], mcc_to_map=[1, 4],
                )
                ui = display.call_args.args[0]
                find(ui, "Preview I0").click()
                find(ui, "Apply").click()
                sync = plotting._GLOBAL_SYNC_OBJ
                ctx = sync.summary_dash.ctx
                np.testing.assert_allclose(ctx["ext_i0_values"], [5., 4.])
                np.testing.assert_allclose(ctx["mcc_data"]["mcc4"], [10., 8.])
                np.testing.assert_allclose(ctx["mcc_maps"]["mcc1"][1, :7], np.arange(1., 8.))
                self.assertTrue(np.all(np.isnan(ctx["mcc_maps"]["mcc1"][1, 7:])))
                self.assertTrue(np.all(np.isnan(ctx["stack_maps"]["sdd1"][1, 7:])))
                sync.summary_dash.update_plots(sync.current_roi, sync.current_poly, sync.mode)
                np.testing.assert_allclose(sync.summary_dash.mcc_lines_norm[1].get_ydata(), [1., 1.])
                np.testing.assert_allclose(sync.summary_dash.det_lines_raw["sdd1"].get_ydata(), [900., 1400.])
                sdd_row = next(row for row in sync.dashboards if row.name == "sdd1")
                mcc_row = next(row for row in sync.dashboards if row.name == "mcc1")
                np.testing.assert_allclose(sdd_row.sc_avg.get_array(), [150.] * 7 + [100.] * 2)
                np.testing.assert_allclose(mcc_row.sc_avg.get_array(), np.arange(1., 10.))
                sdd_row.update_energy(1)
                self.assertTrue(np.all(np.ma.getmaskarray(sdd_row.sc_en.get_array())[7:]))
                sync.force_global_refresh()
                np.testing.assert_allclose(sync.summary_dash.mcc_lines_norm[1].get_ydata(), [1., 1.])
                np.testing.assert_allclose(sync.summary_dash.det_lines_raw["sdd1"].get_ydata(), [900., 1400.])
                np.testing.assert_allclose(sdd_row.sc_avg.get_array(), [150.] * 7 + [100.] * 2)
                ctx["ext_i0_values"][1] = 0.
                sync.summary_dash.update_plots(sync.current_roi, sync.current_poly, sync.mode)
                self.assertTrue(np.isnan(sync.summary_dash.det_lines_norm["sdd1"].get_ydata()[1]))
                self.assertTrue(np.isnan(sync.summary_dash.mcc_lines_norm[1].get_ydata()[1]))
                with patch("analyze_sgm_bsky_data.save_last_dir"), \
                     patch.object(plotting, "get_tk_root", return_value=None), \
                     patch.object(plotting, "safe_messagebox_showinfo"):
                    sync.summary_dash.save_summary_csv(None)
                output = next(Path(folder).glob("*_summary.csv"))
                rows = [line.split(",") for line in output.read_text(encoding="utf-8-sig").splitlines()
                        if line and not line.startswith("#")]
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[1][2], "1400.00")
                self.assertEqual(rows[1][5], "nan")
                self.assertEqual(rows[1][-2:], ["nan", "nan"])
                Path(spectra[101.]).write_bytes(b"")
                sync._last_refresh_roi = None
                sync.force_global_refresh()
                sync.broadcast_energy(1)
                self.assertTrue(np.all(np.isnan(ctx["stack_maps"]["sdd1"][1])))
                self.assertTrue(np.isnan(sync.summary_dash.det_lines_raw["sdd1"].get_ydata()[1]))
                self.assertTrue(np.all(np.ma.getmaskarray(sdd_row.sc_en.get_array())))

    def test_short_first_sdd_file_does_not_discard_later_coordinates(self):
        x, y = np.meshgrid(np.linspace(0, 0.2, 3), np.linspace(0, 0.2, 3))
        with tempfile.TemporaryDirectory() as folder:
            spectra, mcc = {}, {}
            for energy, count in ((100., 7), (101., 9)):
                spectra[energy] = str(Path(folder) / f"sdd_{energy}.bin")
                np.ones((count, 256), dtype=np.uint32).tofile(spectra[energy])
                mcc[energy] = str(Path(folder) / f"mcc_{energy}.csv")
                Path(mcc[energy]).write_text("ch1\n" + "2\n" * count, encoding="utf-8")
            pack = {
                "scan_name": "short first scan", "save_dir": folder, "energies": [100., 101.],
                "x": x.ravel(), "y": y.ravel(), "sdd_files": {"sdd1": spectra}, "mcc_files": mcc,
            }
            with patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                 patch.object(plotting, "display") as display, \
                 patch.object(plotting, "Synchronizer", side_effect=KeyboardInterrupt):
                plotting.plot_sgm_bsky_data(pack, mcc_to_map=[1])
                ui = display.call_args.args[0]
                find(ui, "Preview I0").click()
                with self.assertRaises(KeyboardInterrupt):
                    find(ui, "Apply").click()
            self.assertEqual(pack["mcc_maps"]["mcc1"].shape, (2, 9))
            self.assertTrue(np.all(np.isnan(pack["mcc_maps"]["mcc1"][0, 7:])))
            np.testing.assert_array_equal(pack["mcc_maps"]["mcc1"][1], np.full(9, 2.))

    def test_external_shift_and_multiplication_are_applied(self):
        ui = self.preview(external=True)
        find(ui, "Constant").value = True
        find(ui, "Operation:").value = "Multiply"
        find(ui, "Value:").value = 2.
        find(ui, "Energy shift").value = True
        find(ui, "Shift (eV):").value = 1.5
        find(ui, "Apply").click()
        result = self.finish.call_args.args[0]
        np.testing.assert_array_equal(result[0], self.y * 2.)
        self.assertEqual(result[2:], (2., "Multiply", True, 1.5))

    def test_bn_correction_csv_header_is_readable_with_windows_encoding(self):
        with patch.object(plotting, "HAS_SF", True), patch.object(plotting, "sf", return_value=np.full(15, 2.)):
            processed, _, _, description = plotting.compute_modified_i0(
                self.x, self.y, False, 11, False, "Add", 0.,
                False, 0., True, "BN", 2.1, 0.1, False
            )
        np.testing.assert_array_equal(processed, self.y / 2.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bn_corrected.csv"
            rows = [f"# Normalization: External I0{description}", "100.00,2.000000"]
            plotting.save_csv_idl(path, rows)
            data = path.read_bytes()
            data.decode("cp1252")
            text = data.decode("utf-8-sig")
        self.assertIn("density=2.1", text)
        self.assertIn("thickness=0.1 um", text)
        self.assertTrue(text.endswith("100.00,2.000000"))

    @unittest.skipUnless(plotting.HAS_TK, "Desktop I0 dialog requires tkinter")
    def test_desktop_bn_correction_uses_windows_readable_metadata(self):
        def value(val):
            return Mock(get=Mock(return_value=val))

        dialog = SimpleNamespace(
            do_smooth=value(False), do_const_offset=value(False),
            cb_const_op=value("Add"), i0_calib_enabled=value(False),
            i0_energy_shift=value(0.), do_od_divide=value(True),
            od_compound=value("BN"), od_density=value(2.1),
            od_thickness=value(0.1), do_autoscale=value(True),
            cb_e=value("Energy"), cb_i=value("I0"),
            x_final=self.x, y_final=self.y / 2., _close_dialog=Mock(),
        )
        plotting.ExternalI0PreviewDialog.on_apply(dialog)
        description = dialog.result[4]
        description.encode("utf-8").decode("cp1252")
        self.assertIn("density=2.1", description)
        self.assertIn("thickness=0.1 um", description)
        self.assertIn("auto-scaled", description)
        np.testing.assert_array_equal(dialog.result[3], self.y / 2.)

    def test_synchronous_desktop_return_and_deferred_notebook_continuation(self):
        def direct(*args, **kwargs):
            if False:
                yield
            return "sync"

        with patch.object(plotting, "_plot_sgm_bsky_data", direct):
            self.assertEqual(plotting.plot_sgm_bsky_data({}), "sync")

        results = []
        def deferred(*args, **kwargs):
            result = yield self.x, self.y, "Test I0", False
            results.append(result)
            return "sync"

        with patch.object(plotting, "_plot_sgm_bsky_data", deferred), patch.object(plotting, "display") as display:
            self.assertIsNone(plotting.plot_sgm_bsky_data({}))
            container = display.call_args.args[0]
            self.assertEqual(results, [])
            find(container, "Smooth").value = True
            find(container, "Apply").click()
            np.testing.assert_allclose(results[0][0], plotting.savgol_filter(self.y, 11, 2))

    def test_notebook_internal_uses_widgets_regardless_of_desktop_gui(self):
        for desktop_gui in (True, False):
            with self.subTest(desktop_gui=desktop_gui):
                pack = self.scan_pack()
                with patch.object(plotting, "HAS_GUI", desktop_gui), \
                     patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                     patch.object(plotting, "get_tk_root") as root, \
                     patch("builtins.input") as prompt, \
                     patch.object(plotting, "display") as display, \
                     patch.object(plotting, "Synchronizer", side_effect=KeyboardInterrupt):
                    plotting.plot_sgm_bsky_data(pack)
                    ui = display.call_args.args[0]
                    find(ui, "Preview I0").click()
                    with self.assertRaises(KeyboardInterrupt):
                        find(ui, "Apply").click()
                    root.assert_not_called()
                    prompt.assert_not_called()
                np.testing.assert_array_equal(pack["ext_i0_values"], [4., 8.])

    def scan_pack(self):
        return {
            "scan_name": "test scan", "sample_name": "test scan",
            "energies": [100., 101.], "sdd_files": {},
            "mcc_data": {100.: np.array([[4.]]), 101.: np.array([[8.]])},
        }

    def test_default_spatial_roi_covers_trimmed_scan_and_explicit_roi_is_retained(self):
        x, y = np.meshgrid(np.linspace(0., 4., 9), np.linspace(10., 13., 7))
        pack = {
            "scan_name": "rectangular scan", "energies": [100.],
            "x": x.ravel(), "y": y.ravel(), "sdd_files": {},
            "x_trim": 0.5, "y_trim": 0.5,
        }
        cases = (
            (None, [0.5, 3.5, 10.5, 12.5]),
            ([1., 2., 11., 12.], [1., 2., 11., 12.]),
        )
        for requested, expected in cases:
            with self.subTest(requested=requested), \
                    patch.object(plotting.elem_roi_utils, "auto_detect_and_fit_stack_roi",
                                 side_effect=KeyboardInterrupt) as fit:
                work = plotting._plot_sgm_bsky_data(
                    pack, auto_element_roi=True, map_roi=requested, notebook=True,
                )
                with self.assertRaises(KeyboardInterrupt):
                    next(work)
                self.assertEqual(fit.call_args.kwargs["map_roi"], expected)
                mask = plotting.get_dynamic_mask(
                    pack["x"], pack["y"], pack["x_trim"], pack["y_trim"], roi=expected,
                )
                if requested is None:
                    trimmed = plotting.get_dynamic_mask(
                        pack["x"], pack["y"], pack["x_trim"], pack["y_trim"],
                    )
                    np.testing.assert_array_equal(mask, trimmed)
                else:
                    self.assertLess(mask.sum(), 35)

    def test_apply_mounts_map_controls_and_preserves_stack_controls(self):
        from ipympl.backend_nbagg import Canvas

        def widget_tree(widget):
            yield widget
            for child in getattr(widget, "children", ()):
                yield from widget_tree(child)

        backend = plotting.plt.get_backend()
        self.addCleanup(plotting.plt.switch_backend, backend)
        plotting.plt.switch_backend("module://ipympl.backend_nbagg")
        self.addCleanup(plotting.plt.close, "all")
        x, y = np.meshgrid(np.linspace(0, 4., 3), np.linspace(10., 13., 3))
        with tempfile.TemporaryDirectory() as folder:
            spectra = Path(folder) / "sdd1.out"
            np.arange(9 * 256, dtype=np.uint32).tofile(spectra)
            for energies in ([425.], [425., 426.]):
                with self.subTest(energies=energies), \
                     patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                     patch.object(plotting, "display") as display:
                    pack = {
                        "scan_name": "map test", "sample_name": "map test", "save_dir": folder,
                        "energies": energies, "x": x.ravel(), "y": y.ravel(),
                        "sdd_files": {"sdd1": dict.fromkeys(energies, str(spectra))},
                        "mcc_data": {e: np.full((9, 1), 4.) for e in energies},
                    }
                    plotting.plot_sgm_bsky_data(pack, xrf_roi=(1500, 1700))
                    ui = display.call_args.args[0]
                    find(ui, "Preview I0").click()
                    find(ui, "Apply").click()
                    display.assert_called_once()

                    widgets = list(widget_tree(ui))
                    canvases = [widget for widget in widgets if isinstance(widget, Canvas)]
                    image_export = next(w for w in widgets if "Save All Images" in getattr(w, "description", ""))
                    self.assertIsNotNone(find(ui, "Image Contrast %:"))
                    self.assertTrue(find(ui, "Point Size:").disabled)
                    self.assertIsNotNone(find(ui, "Enable Deconv"))
                    self.assertIsNotNone(find(ui, "Hist Scope:"))
                    sync = plotting._GLOBAL_SYNC_OBJ
                    self.assertEqual(sync.current_roi, [0., 4., 10., 13.])
                    context = sync.summary_dash.ctx
                    np.testing.assert_array_equal(
                        context["summary_data"]["sdd1"],
                        context["stack_maps"]["sdd1"].sum(axis=1),
                    )
                    export_controls = next(
                        panel for panel in sync.dashboard_widget.children
                        if image_export in list(widget_tree(panel))
                    )
                    expected_index = 1 if len(energies) == 1 else 2
                    self.assertIs(sync.dashboard_widget.children[expected_index], export_controls)
                    if len(energies) > 1:
                        self.assertIn(
                            sync.summary_dash.fig.canvas,
                            list(widget_tree(sync.dashboard_widget.children[expected_index - 1])),
                        )
                    self.assertIn(find(ui, "Switch to Polygon"), export_controls.children[0].children)
                    self.assertIn(find(ui, "Switch to Gray"), export_controls.children[0].children)
                    self.assertEqual(image_export.button_style, "primary")
                    self.assertIn(sync.dashboards[0].fig.canvas, canvases)
                    with patch.object(sync.summary_dash, "request_image_export") as export:
                        image_export.click()
                        export.assert_called_once()

                    if len(energies) == 1:
                        self.assertNotIn(sync.summary_dash.fig.canvas, canvases)
                        self.assertFalse(any("Save XANES" in getattr(w, "description", "") for w in widgets))
                    else:
                        self.assertIn(sync.summary_dash.fig.canvas, canvases)
                        self.assertTrue(any("Save XANES" in getattr(w, "description", "") for w in widgets))

                    find(ui, "Switch to Polygon").click()
                    self.assertEqual(sync.mode, "poly")
                    find(ui, "Switch to Rectangle").click()
                    self.assertEqual(sync.mode, "rect")
                    find(ui, "Switch to Gray").click()
                    self.assertFalse(sync.use_color)
                    find(ui, "Switch to Color").click()
                    self.assertTrue(sync.use_color)
                    self.assertIsNone(sync.summary_dash.btn_toggle)
                    self.assertIsNone(sync.summary_dash.btn_theme)
                    figure_exports = ("btn_save_xrd", "btn_save_imgs", "btn_save_pm4d")
                    if len(energies) > 1:
                        figure_exports += ("btn_save_xanes", "btn_save_pm3d")
                    for name in figure_exports:
                        self.assertIsNone(getattr(sync.summary_dash, name))
                    self.assertFalse(any(
                        text.get_text().startswith("Save ")
                        for ax in sync.summary_dash.fig.axes for text in ax.texts
                    ))
                    desktop = plotting.SummaryDashboard(
                        sync, dict(sync.summary_dash.ctx, notebook=False)
                    )
                    desktop.plot()
                    for name in figure_exports:
                        self.assertIsNotNone(getattr(desktop, name))
                    self.assertIsNotNone(desktop.btn_toggle)
                    self.assertIsNotNone(desktop.btn_theme)

    def test_scatter_point_size_updates_all_maps_and_survives_zoom(self):
        backend = plotting.plt.get_backend()
        self.addCleanup(plotting.plt.switch_backend, backend)
        plotting.plt.switch_backend("module://ipympl.backend_nbagg")
        self.addCleanup(plotting.plt.close, "all")
        x, y = np.meshgrid(np.linspace(0, 0.2, 3), np.linspace(0, 0.2, 3))
        with tempfile.TemporaryDirectory() as folder:
            spectra = Path(folder) / "sdd1.out"
            np.arange(9 * 256, dtype=np.uint32).tofile(spectra)
            mcc = Path(folder) / "mcc.csv"
            mcc.write_text("ch1\n" + "\n".join(str(v) for v in range(1, 10)), encoding="utf-8")
            energies = [425., 426.]
            pack = {
                "scan_name": "map test", "sample_name": "map test", "save_dir": folder,
                "energies": energies, "x": x.ravel(), "y": y.ravel(),
                "sdd_files": {"sdd1": dict.fromkeys(energies, str(spectra))},
                "mcc_files": dict.fromkeys(energies, str(mcc)),
                "mcc_data": {e: np.full((9, 1), 4.) for e in energies},
            }
            with patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                 patch.object(plotting, "display") as display:
                plotting.plot_sgm_bsky_data(pack, as_scatter_plot=True, mcc_to_map=[1])
                ui = display.call_args.args[0]
                find(ui, "Preview I0").click()
                find(ui, "Apply").click()

                sync = plotting._GLOBAL_SYNC_OBJ
                self.assertEqual({row.name for row in sync.dashboards}, {"sdd1", "mcc1"})
                slider = find(ui, "Point Size:")
                self.assertFalse(slider.disabled)
                self.assertEqual(slider.value, 1.0)
                artists = [artist for row in sync.dashboards for artist in (row.sc_en, row.sc_avg)]
                original_sizes = [artist.get_sizes().copy() for artist in artists]
                original_data = [artist.get_array().copy() for artist in artists]
                for scale in (0.8, 1.2):
                    slider.value = scale
                    for artist, size, data in zip(artists, original_sizes, original_data):
                        np.testing.assert_allclose(artist.get_sizes(), size * scale ** 2)
                        np.testing.assert_array_equal(artist.get_array(), data)

                for row in sync.dashboards:
                    for ax, artist in zip(row.ax[:2], (row.sc_en, row.sc_avg)):
                        ax.set_xlim(0., 0.1)
                        ax.set_ylim(0., 0.1)
                        expected = plotting.compute_optimal_scatter_size(
                            ax, x.ravel(), y.ravel(), view_xlim=ax.get_xlim(),
                            view_ylim=ax.get_ylim(), point_scale=1.2,
                        )
                        np.testing.assert_allclose(artist.get_sizes(), [expected])
                slider.value = 1.0
                for row in sync.dashboards:
                    for ax, artist in zip(row.ax[:2], (row.sc_en, row.sc_avg)):
                        expected = plotting.compute_optimal_scatter_size(
                            ax, x.ravel(), y.ravel(), view_xlim=ax.get_xlim(),
                            view_ylim=ax.get_ylim(),
                        )
                        np.testing.assert_allclose(artist.get_sizes(), [expected])

                from matplotlib.axes import Axes
                with patch.object(plotting, "get_masked_triangulation", return_value=None), \
                     patch.object(Axes, "tripcolor", side_effect=ValueError("Invalid triangulation")):
                    plotting.plot_sgm_bsky_data(pack, as_scatter_plot=False, mcc_to_map=[1])
                    fallback_ui = display.call_args.args[0]
                    find(fallback_ui, "Preview I0").click()
                    find(fallback_ui, "Apply").click()
                    fallback_sync = plotting._GLOBAL_SYNC_OBJ
                    fallback_slider = find(fallback_ui, "Point Size:")
                    self.assertFalse(fallback_slider.disabled)
                    fallback_artists = [
                        artist for row in fallback_sync.dashboards
                        for artist in (row.sc_en, row.sc_avg)
                    ]
                    fallback_sizes = [artist.get_sizes().copy() for artist in fallback_artists]
                    fallback_slider.value = 0.8
                    for artist, size in zip(fallback_artists, fallback_sizes):
                        np.testing.assert_allclose(artist.get_sizes(), size * 0.8 ** 2)

    def test_external_notebook_browses_and_uses_selected_columns(self):
        pack = self.scan_pack()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.csv"
            path.write_text("Energy,I0,Alternate\n101,80,2\n100,40,1\n", encoding="utf-8")
            pack["h5_dir"] = folder
            with patch.object(plotting, "get_ipython", return_value=SimpleNamespace(kernel=object())), \
                 patch.object(plotting, "safe_filedialog_call") as dialog, \
                 patch("builtins.input") as prompt, \
                 patch.object(plotting, "display") as display, \
                 patch.object(plotting, "Synchronizer", side_effect=KeyboardInterrupt):
                plotting.plot_sgm_bsky_data(pack)
                ui = display.call_args.args[0]
                find(ui, "Source:").value = "external"
                self.assertTrue(find(ui, "Preview I0").disabled)
                find(ui, "Files (.csv, .txt):").value = path.name
                find(ui, "Select File").click()
                find(ui, "Intensity:").value = "Energy"
                find(ui, "Preview I0").click()
                self.assertIsNone(find(ui, "Apply"))
                find(ui, "Intensity:").value = "Alternate"
                find(ui, "Preview I0").click()
                with self.assertRaises(KeyboardInterrupt):
                    find(ui, "Apply").click()
                dialog.assert_not_called()
                prompt.assert_not_called()
        np.testing.assert_array_equal(pack["ext_i0_values"], [1., 2.])
        self.assertIn("reference.csv [Alternate]", pack["i0_source"])


if __name__ == "__main__":
    unittest.main()
