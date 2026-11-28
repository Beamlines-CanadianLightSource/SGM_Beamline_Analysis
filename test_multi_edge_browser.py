import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import analyze_sgm_bsky_data as single_loader
import multi_edge_batch
import multi_edge_browser as browser
import plot_sgm_bsky_data_batch as batch


def find(widget, description):
    if getattr(widget, "description", None) == description:
        return widget
    for child in getattr(widget, "children", ()):
        found = find(child, description)
        if found is not None:
            return found
    return None


class MultiEdgeBrowserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = {}
        for edge in ("c", "o"):
            folder = self.root / f"sample_{edge}_k_stack"
            folder.mkdir()
            path = folder / "stack_data.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("map_data/energy", data=[100., 101., 102.])
                handle.create_dataset("hexapod_waves/x", data=[0., 1.])
                handle.create_dataset("hexapod_waves/y", data=[0., 1.])
            self.paths[edge] = str(path)
            for index, energy in enumerate((100., 101., 102.)):
                energy_dir = folder / f"stack_data_{energy:.2f}eV".replace(".", "_")
                energy_dir.mkdir()
                (energy_dir / "mcc.csv").write_text(
                    f"ch1,ch4\n{2 + index},12\n{2 + index},12\n"
                )
                spectra = np.zeros((2, 256), dtype=np.uint32)
                spectra[:, 20] = 5
                spectra.tofile(energy_dir / "sdd1.out")
        self.unknown = self.root / "other.h5"
        self.unknown.touch()
        self.external = self.root / "reference.csv"
        self.external.write_text("Energy,I0,Alternate\n100,10,20\n101,20,40\n102,40,80\n")
        batch.plt.switch_backend("Agg")
        self.addCleanup(batch.plt.close, "all")

    def launch(self):
        with patch.object(browser, "display") as display:
            groups = browser.browse_multi_edge_batches()
        return groups, display.call_args.args[0]

    def choose_folder(self, ui):
        find(ui, "Folder:").value = str(self.root)
        find(ui, "Add Current Folder").click()

    def test_suggestions_do_not_merge_distinct_edges_or_ambiguous_names(self):
        self.assertEqual(browser._suggest_edge(str(self.root / "sample_fe_l3_stack" / "scan.h5")), "Fe-L3")
        self.assertEqual(browser._suggest_edge(str(self.root / "sample_fe_l2_stack" / "scan.h5")), "Fe-L2")
        self.assertIsNone(browser._suggest_edge(str(self.root / "sample_c_k_o_k_stack" / "scan.h5")))
        self.assertIsNone(browser._suggest_edge(str(self.unknown)))

    def test_browse_review_and_process_mixed_i0_without_typing_paths(self):
        groups, ui = self.launch()
        self.choose_folder(ui)
        scans = find(ui, "Scans:")
        self.assertEqual(len(scans.options), 3)
        self.assertTrue(any("UNASSIGNED" in label for label, _ in scans.options))
        find(ui, "Configure edges").click()
        self.assertIn("UNASSIGNED", ui.children[1].value)
        scans.value = (str(self.unknown),)
        find(ui, "Exclude selected").click()
        find(ui, "Configure edges").click()
        accordion = ui.children[6].children[1]
        self.assertEqual([accordion.get_title(i) for i in range(2)], ["C-K", "O-K"])
        carbon, oxygen = accordion.children
        find(carbon, "I0 source:").value = "external"
        find(carbon, "Folder:").value = str(self.root)
        find(carbon, "Files (.csv, .txt):").value = self.external.name
        find(carbon, "Select File").click()
        find(carbon, "Intensity:").value = "Alternate"
        find(carbon, "Modify I0").value = True
        find(carbon, "Constant:").value = 1.
        for panel in (carbon, oxygen):
            find(panel, "Apply SDD calibration").value = False
            find(panel, "ROI:").value = "channel"
        find(ui, "Review settings").click()
        self.assertEqual(set(groups), {"C-K", "O-K"})
        self.assertEqual(groups["C-K"]["paths"], [self.paths["c"]])
        self.assertEqual(groups["O-K"]["paths"], [self.paths["o"]])
        self.assertEqual(groups["C-K"]["i0"]["path"], str(self.external))
        self.assertEqual(groups["C-K"]["i0"]["intensity_column"], "Alternate")
        self.assertEqual(groups["O-K"]["i0"]["source"], "internal")
        self.assertEqual(groups["C-K"]["settings"]["const_val"], 1.)
        with patch.object(single_loader, "save_last_dir"), \
                patch("IPython.get_ipython", return_value=None), \
                patch.object(batch.plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            multi_edge_batch.process_multi_edge_batches(groups)
        figures = [batch.plt.figure(number) for number in batch.plt.get_fignums()]
        normalized = [fig for fig in figures if fig._suptitle
                      and fig._suptitle.get_text().startswith("Batch NORMALIZED")]
        self.assertEqual(len(normalized), 2)
        np.testing.assert_allclose(normalized[0].axes[0].lines[0].get_ydata(), 10 / np.array([21., 41., 81.]))
        np.testing.assert_allclose(normalized[1].axes[0].lines[0].get_ydata(), [5., 10 / 3, 2.5])
        find(carbon, "Constant:").value = 2.
        self.assertEqual(groups, {})
        self.assertIn("Review them again", ui.children[7].value)

    def test_missing_external_file_blocks_review_and_assignments_are_editable(self):
        groups, ui = self.launch()
        self.choose_folder(ui)
        scans = find(ui, "Scans:")
        scans.value = (str(self.unknown),)
        find(ui, "Edge:").value = "o-k"
        find(ui, "Assign selected").click()
        find(ui, "Configure edges").click()
        accordion = ui.children[6].children[1]
        carbon = accordion.children[0]
        find(carbon, "I0 source:").value = "external"
        find(ui, "Review settings").click()
        self.assertEqual(groups, {})
        self.assertIn("select an existing external I0", ui.children[7].value)
        find(carbon, "Enable edge").value = False
        find(ui, "Review settings").click()
        self.assertEqual(groups["O-K"]["paths"], sorted([self.paths["o"], str(self.unknown)]))

    def test_failed_folder_browse_invalidates_previously_reviewed_settings(self):
        groups, ui = self.launch()
        self.choose_folder(ui)
        scans = find(ui, "Scans:")
        scans.value = (str(self.unknown),)
        find(ui, "Exclude selected").click()
        find(ui, "Configure edges").click()
        find(ui, "Review settings").click()
        self.assertTrue(groups)
        with patch.object(browser, "_scan_folder", side_effect=PermissionError("access denied")):
            find(ui, "Add Current Folder").click()
        self.assertEqual(groups, {})
        self.assertIn("access denied", ui.children[1].value)


if __name__ == "__main__":
    unittest.main()
