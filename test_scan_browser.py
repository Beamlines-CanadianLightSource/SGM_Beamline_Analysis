import __main__
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import alignment_utils
import analyze_sgm_bsky_data as loader


def find(widget, description):
    if getattr(widget, "description", None) == description:
        return widget
    for child in getattr(widget, "children", ()):
        found = find(child, description)
        if found is not None:
            return found
    return None


class ScanBrowserTests(unittest.TestCase):
    def test_notebook_loading_cell_selects_browser_only_for_headless_kernel(self):
        project = Path(__file__).resolve().parent
        for name in ("SGM_BSky_Data_Analysis.ipynb", "SGM_BSky_Data_Analysis-4quad.ipynb"):
            notebook = json.loads((project / name).read_text(encoding="utf-8"))
            source = next(
                "".join(cell["source"]) for cell in notebook["cells"]
                if "sgm_data = analyze_sgm_bsky_data()" in "".join(cell.get("source", []))
            )
            for gui, kernel in ((False, True), (True, True), (False, False)):
                with self.subTest(notebook=name, gui=gui, kernel=kernel):
                    load = Mock(return_value={"scan": "desktop"})
                    browse = Mock()
                    namespace = {
                        "analyze_sgm_bsky_data": load,
                        "browse_beamline_data": browse,
                        "sgm_data": {"scan": "old"},
                    }
                    shell = SimpleNamespace(kernel=object()) if kernel else None
                    with patch.object(alignment_utils, "HAS_GUI", gui), \
                            patch("IPython.get_ipython", return_value=shell):
                        exec(source, namespace)
                    if not gui and kernel:
                        browse.assert_called_once_with()
                        load.assert_not_called()
                        self.assertIsNone(namespace["sgm_data"])
                    else:
                        browse.assert_not_called()
                        load.assert_called_once_with()
                        self.assertEqual(namespace["sgm_data"], {"scan": "desktop"})

    def test_inline_browser_sets_scan_only_after_success_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.h5"
            path.touch()
            ui = loader.browse_beamline_data(start_dir=folder, auto_display=False)
            find(ui, "Files (.h5):").value = path.name
            select = find(ui, "Select File")
            with patch.object(__main__, "sgm_data", None, create=True), \
                    patch.object(loader, "analyze_sgm_bsky_data", return_value={"scan": "ok"}) as load:
                select.click()
                load.assert_called_once_with(str(path))
                self.assertEqual(__main__.sgm_data, {"scan": "ok"})
                self.assertIn("Successfully loaded", ui.children[-2].value)
            with patch.object(__main__, "sgm_data", {"scan": "old"}, create=True), \
                    patch.object(loader, "analyze_sgm_bsky_data", return_value=None):
                select.click()
                self.assertIsNone(__main__.sgm_data)
                self.assertIn("Loading failed", ui.children[-2].value)


if __name__ == "__main__":
    unittest.main()
