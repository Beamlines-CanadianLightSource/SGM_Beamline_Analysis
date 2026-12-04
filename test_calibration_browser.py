from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ipywidgets as widgets

import calibrate_sdd_xrf as calibration


def walk(widget):
    yield widget
    for child in getattr(widget, "children", ()):
        yield from walk(child)


def find(widget, description):
    return next(child for child in walk(widget) if getattr(child, "description", None) == description)


class CalibrationBrowserTests(unittest.TestCase):
    def setUp(self):
        load_calibration = patch.object(calibration.calib_utils, "load_calibration", return_value={})
        load_calibration.start()
        self.addCleanup(load_calibration.stop)
        self.gui = calibration.SDDCalibrationGUI()

    def test_only_one_load_action_and_auto_routes_by_kernel_gui(self):
        descriptions = [w.description for w in walk(self.gui.ui) if isinstance(w, widgets.Button)]
        self.assertEqual(descriptions.count("Load Standard Scan"), 1)
        self.assertNotIn("Browse Beamline Data", descriptions)
        for desktop in (True, False):
            with self.subTest(desktop=desktop), \
                    patch.object(calibration, "HAS_GUI", desktop), \
                    patch.object(calibration, "analyze_sgm_bsky_data", return_value={"scan": "test"}) as load, \
                    patch.object(self.gui, "on_browse_clicked") as inline, \
                    patch.object(self.gui, "_apply_loaded_data_pack") as apply:
                self.gui.btn_load.click()
                if desktop:
                    load.assert_called_once_with()
                    apply.assert_called_once()
                    inline.assert_not_called()
                else:
                    load.assert_not_called()
                    apply.assert_not_called()
                    inline.assert_called_once()

    def test_inline_override_browses_local_folder_and_loads_selected_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "standard.h5"
            path.touch()
            with patch.object(calibration, "HAS_GUI", True), \
                    patch("analyze_sgm_bsky_data.os.getcwd", return_value=folder), \
                    patch("analyze_sgm_bsky_data.os.path.isdir", side_effect=lambda p: p == folder), \
                    patch.object(calibration, "analyze_sgm_bsky_data", return_value={"scan": "test"}) as load, \
                    patch.object(self.gui, "_apply_loaded_data_pack") as apply:
                self.gui.browser_mode.value = "inline"
                self.gui.btn_load.click()
                find(self.gui.browser_box, "Files (.h5):").value = path.name
                find(self.gui.browser_box, "Select File").click()
                load.assert_called_once_with(str(path))
                apply.assert_called_once()
                self.assertEqual(self.gui.browser_box.children, ())

    def test_changing_mode_closes_inline_browser_and_desktop_cancel_preserves_data(self):
        self.gui.browser_mode.value = "inline"
        with patch.object(calibration, "browse_beamline_data", return_value=widgets.VBox()):
            self.gui.btn_load.click()
        self.assertTrue(self.gui.browser_box.children)
        self.gui.browser_mode.value = "desktop"
        self.assertEqual(self.gui.browser_box.children, ())
        original = {"scan": "previous"}
        self.gui.data_pack = original
        with patch.object(calibration, "HAS_GUI", True), \
                patch.object(calibration, "analyze_sgm_bsky_data", return_value=None), \
                patch.object(self.gui, "_apply_loaded_data_pack") as apply:
            self.gui.btn_load.click()
        self.assertIs(self.gui.data_pack, original)
        apply.assert_not_called()

    def test_unavailable_desktop_and_failed_inline_load_show_status(self):
        self.gui.browser_mode.value = "desktop"
        with patch.object(calibration, "HAS_GUI", False), \
                patch.object(calibration, "analyze_sgm_bsky_data") as load:
            self.gui.btn_load.click()
        load.assert_not_called()
        self.assertIn("Inline", self.gui.status.value)

        captured = {}
        def browser(**kwargs):
            captured.update(kwargs)
            return widgets.VBox()

        self.gui.browser_mode.value = "inline"
        with patch.object(calibration, "browse_beamline_data", side_effect=browser), \
                patch.object(calibration, "analyze_sgm_bsky_data", return_value=None), \
                patch.object(self.gui, "_apply_loaded_data_pack") as apply:
            self.gui.btn_load.click()
            captured["on_load"]("unreadable.h5")
        apply.assert_not_called()
        self.assertIn("failed", self.gui.status.value.lower())
        self.assertTrue(self.gui.browser_box.children)


if __name__ == "__main__":
    unittest.main()
