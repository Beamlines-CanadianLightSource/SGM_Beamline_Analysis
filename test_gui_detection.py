import ast
import builtins
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


MODULE_PATHS = (
    Path(__file__).with_name("alignment_utils.py"),
)


def load_dialog_helpers(path, platform, os_name="posix", environ=None, tkinter_available=True):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    detection = next(node for node in tree.body if isinstance(node, ast.Try))
    dialog = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "safe_filedialog_call"
    )
    tkinter = SimpleNamespace(
        messagebox=Mock(), simpledialog=Mock(), filedialog=Mock(),
    )

    def import_module(name, *args, **kwargs):
        if name == "tkinter":
            if not tkinter_available:
                raise ModuleNotFoundError("No module named 'tkinter'")
            return tkinter
        return builtins.__import__(name, *args, **kwargs)

    namespace = {
        "__builtins__": dict(vars(builtins), __import__=import_module),
        "os": SimpleNamespace(name=os_name, environ=environ or {}),
        "sys": SimpleNamespace(platform=platform),
        "console_log": Mock(),
    }
    isolated = ast.Module(body=[detection, dialog], type_ignores=[])
    exec(compile(isolated, str(path), "exec"), namespace)
    return namespace


class GuiDetectionTests(unittest.TestCase):
    def test_platform_detection_and_missing_tkinter(self):
        cases = (
            ("darwin", "posix", {}, True, True),
            ("win32", "nt", {}, True, True),
            ("linux", "posix", {}, True, False),
            ("linux", "posix", {"DISPLAY": ":0"}, True, True),
            ("linux", "posix", {"WAYLAND_DISPLAY": "wayland-0"}, True, True),
            ("darwin", "posix", {}, False, False),
        )
        for path in MODULE_PATHS:
            for platform, os_name, environ, available, expected in cases:
                with self.subTest(path=path, platform=platform, environ=environ, tk=available):
                    namespace = load_dialog_helpers(path, platform, os_name, environ, available)
                    self.assertEqual(namespace["HAS_GUI"], expected)

    def test_macos_file_picker_uses_subprocess_not_path_prompt(self):
        for path in MODULE_PATHS:
            with self.subTest(path=path):
                namespace = load_dialog_helpers(path, "darwin")
                result = SimpleNamespace(
                    stdout='{"path": "/Users/example/scan.h5"}', stderr="",
                )
                with patch("subprocess.run", return_value=result) as run, \
                        patch.dict(namespace, input=Mock(side_effect=AssertionError("Unexpected path prompt"))):
                    selected = namespace["safe_filedialog_call"](
                        "askopenfilename", title="Select HDF5 Stack File",
                    )
                self.assertEqual(selected, "/Users/example/scan.h5")
                run.assert_called_once()

    def test_headless_linux_keeps_path_prompt(self):
        for path in MODULE_PATHS:
            with self.subTest(path=path):
                namespace = load_dialog_helpers(path, "linux")
                prompt = Mock(return_value="/data/scan.h5")
                with patch.dict(namespace, input=prompt), \
                        patch("subprocess.run") as run:
                    selected = namespace["safe_filedialog_call"]("askopenfilename")
                self.assertEqual(selected, "/data/scan.h5")
                prompt.assert_called_once()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
