"""Notebook controls for selecting and configuring separate edge batches."""

import copy
import os
import re
from html import escape

import ipywidgets as widgets
from IPython.display import display

from analyze_sgm_bsky_data import browse_beamline_data
from multi_edge_batch import _plot_options, _settings
from plot_sgm_bsky_data import read_csv_with_comments
from sdd_element_roi_utils import extract_element_and_edge


_EDGE_TAG = re.compile(
    r"(?<![a-z0-9])([a-z]{1,2})[_-]([klmno](?:\d+(?:[klmno]\d+)*)?)(?![a-z0-9])",
    re.IGNORECASE,
)


def _suggest_edge(path):
    names = (os.path.basename(os.path.dirname(path)), os.path.basename(path))
    matches = set()
    for name in names:
        for match in _EDGE_TAG.finditer(name):
            element, edge = match.groups()
            if extract_element_and_edge(f"{element}_{edge}", explicit_only=True)[0]:
                matches.add(f"{element.capitalize()}-{edge.upper()}")
    return next(iter(matches)) if len(matches) == 1 else None


def _scan_folder(folder):
    root = os.path.realpath(folder)
    if not os.path.isdir(root):
        raise ValueError(f"Folder not found: {folder}")
    paths = set()

    def walk_error(error):
        raise error

    for current, dirs, files in os.walk(root, onerror=walk_error):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in files:
            if name.startswith(".") or not name.lower().endswith(".h5"):
                continue
            path = os.path.realpath(os.path.join(current, name))
            if os.path.commonpath([root, path]) != root:
                raise ValueError(f"Scan is outside the selected folder: {path}")
            if os.path.isfile(path):
                paths.add(path)
    if not paths:
        raise ValueError("No HDF5 (.h5) files found in this folder or its subfolders.")
    return root, sorted(paths)


def _edge_controls(edge, folder, invalidate):
    enabled = widgets.Checkbox(value=True, description="Enable edge")
    source = widgets.RadioButtons(
        options=[("Internal Au Mesh I0 (MCC1)", "internal"), ("External I0 file", "external")],
        value="internal", description="I0 source:",
    )
    selected_file = widgets.HTML("No external I0 file selected.")
    energy_column = widgets.Dropdown(description="Energy:")
    intensity_column = widgets.Dropdown(description="Intensity:")
    i0_shift = widgets.FloatText(value=0., description="I0 shift (eV):")
    file_status = widgets.HTML()
    file_box = widgets.VBox()
    selection = {"path": None}

    def select_i0(path):
        selection["path"] = None
        invalidate()
        try:
            frame = read_csv_with_comments(path)
            frame.columns = frame.columns.str.strip()
            if len(frame.columns) < 2 or not frame.columns.is_unique:
                raise ValueError("The I0 file needs separate, uniquely named energy and intensity columns.")
            energy_column.options = intensity_column.options = list(frame.columns)
            energy_column.value = next((col for col in frame if "energy" in col.lower()), frame.columns[0])
            candidates = [col for col in frame if col != energy_column.value]
            intensity_column.value = next((col for col in candidates if any(
                name in col.lower() for name in ("i0", "intensity", "norm", "tey")
            )), candidates[0])
            selection["path"] = os.path.abspath(path)
            selected_file.value = f"Selected I0: <code>{escape(selection['path'])}</code>"
            file_status.value = "Check the selected energy and intensity columns."
        except (OSError, ValueError, TypeError) as error:
            selected_file.value = "No external I0 file selected."
            file_status.value = f"<b style='color:red;'>{escape(str(error))}</b>"

    browser = browse_beamline_data(
        start_dir=folder, on_load=select_i0, file_filter=(".csv", ".txt"),
        title=f"Select external I0 for {edge}", auto_display=False,
    )
    if browser is None:
        raise RuntimeError("The I0 browser requires ipywidgets and IPython.")

    def update_source(_change=None):
        file_box.children = ((browser, selected_file, widgets.HBox([energy_column, intensity_column]),
                              i0_shift, file_status)
                             if source.value == "external" else ())
        invalidate()

    source.observe(update_source, names="value")
    update_source()

    smooth = widgets.Checkbox(value=False, description="Smooth I0")
    window = widgets.IntText(value=11, description="Window:")
    constant = widgets.Checkbox(value=False, description="Modify I0")
    operation = widgets.Dropdown(options=["Add", "Multiply", "Divide"], description="Operation:")
    constant_value = widgets.FloatText(value=0., description="Constant:")
    use_od = widgets.Checkbox(value=False, description="Divide I0 by OD")
    compound = widgets.Text(value="BN", description="Compound:")
    density = widgets.FloatText(value=2.1, description="Density:")
    thickness = widgets.FloatText(value=0.1, description="Thickness:")
    autoscale = widgets.Checkbox(value=True, description="Auto-scale OD")

    use_calibration = widgets.Checkbox(value=True, description="Apply SDD calibration")
    roi_mode = widgets.Dropdown(
        options=[("Automatic element ROI", "auto"), ("Emission energy ROI (eV)", "energy"),
                 ("SDD channel ROI", "channel")],
        value="auto", description="ROI:"
    )
    element = widgets.Text(value=edge.split("-")[0], description="Element:")
    sigma = widgets.FloatText(value=2., description="n sigma:")
    roi_start = widgets.FloatText(value=20., description="ROI start:")
    roi_end = widgets.FloatText(value=40., description="ROI end:")
    roi_details = widgets.VBox()
    energy_shift = widgets.FloatText(value=0., description="Scan shift (eV):")
    waterfall = widgets.Checkbox(value=False, description="Waterfall offsets")
    show_markers = widgets.Checkbox(value=True, description="Show markers")
    use_color = widgets.Checkbox(value=True, description="Use color")
    use_map_roi = widgets.Checkbox(value=False, description="Limit map area")
    x1 = widgets.FloatText(value=0., description="X min:")
    x2 = widgets.FloatText(value=1., description="X max:")
    y1 = widgets.FloatText(value=0., description="Y min:")
    y2 = widgets.FloatText(value=1., description="Y max:")
    map_details = widgets.VBox()

    def update_roi(_change=None):
        roi_details.children = ((widgets.HBox([element, sigma]),)
                                if roi_mode.value == "auto"
                                else (widgets.HBox([roi_start, roi_end]),))
        invalidate()

    def update_map(_change=None):
        map_details.children = ((widgets.HBox([x1, x2]), widgets.HBox([y1, y2]))
                                if use_map_roi.value else ())
        invalidate()

    roi_mode.observe(update_roi, names="value")
    use_map_roi.observe(update_map, names="value")
    update_roi()
    update_map()
    controls = (enabled, energy_column, intensity_column, smooth, window, constant, operation,
                constant_value, i0_shift, use_od, compound, density, thickness, autoscale,
                use_calibration, element, sigma, roi_start, roi_end, energy_shift, waterfall,
                show_markers, use_color, x1, x2, y1, y2)
    for control in controls:
        control.observe(lambda _change: invalidate(), names="value")

    def configuration():
        if not enabled.value:
            return None
        i0 = {"source": source.value}
        if source.value == "external":
            path = selection["path"]
            if not path or not os.path.isfile(path):
                raise ValueError(f"{edge}: select an existing external I0 file.")
            i0.update(path=path, energy_column=energy_column.value,
                      intensity_column=intensity_column.value, energy_shift=i0_shift.value)
        if smooth.value:
            i0["smooth_window"] = window.value
        if constant.value:
            i0["constant"] = {"operation": operation.value, "value": constant_value.value}
        if use_od.value:
            i0["od"] = {"compound": compound.value, "density": density.value,
                        "thickness": thickness.value, "autoscale": autoscale.value}
        plot = {"use_calibration": use_calibration.value, "energy_shift": energy_shift.value,
                "waterfall": waterfall.value, "show_markers": show_markers.value,
                "use_color": use_color.value}
        if roi_mode.value == "auto":
            plot.update(auto_element_roi=True, element=element.value.strip(), n_sigma=sigma.value)
        else:
            plot["xrf_roi" if roi_mode.value == "energy" else "channel_roi"] = [roi_start.value, roi_end.value]
        if use_map_roi.value:
            plot["map_roi"] = [x1.value, x2.value, y1.value, y2.value]
        return {"i0": i0, "settings": _settings(i0, edge),
                "plot": _plot_options(edge, {"plot": plot})}

    panel = widgets.VBox([
        enabled, source, file_box,
        widgets.HTML("<b>Optional I0 processing</b>"),
        widgets.HBox([smooth, window]), widgets.HBox([constant, operation, constant_value]),
        widgets.HBox([use_od, compound, density, thickness, autoscale]),
        widgets.HTML("<b>Plot settings</b>"), use_calibration, roi_mode, roi_details,
        energy_shift, widgets.HBox([waterfall, show_markers, use_color]),
        use_map_roi, map_details,
    ])
    return panel, configuration


def browse_multi_edge_batches():
    """Display an asynchronous notebook setup; return its reviewed batch snapshot."""
    groups = {}
    assignments = {}
    folder_state = {"root": None}
    settings_controls = {}
    status = widgets.HTML("Browse to the scan folder, then select Add Current Folder.")
    review_status = widgets.HTML()
    review_output = widgets.Output()
    settings_box = widgets.VBox()
    selection = widgets.SelectMultiple(
        options=[], description="Scans:", rows=12, layout=widgets.Layout(width="100%"),
    )
    edge_name = widgets.Text(description="Edge:", placeholder="e.g. C-K or Fe-L3")
    assign = widgets.Button(description="Assign selected")
    exclude = widgets.Button(description="Exclude selected")
    configure = widgets.Button(description="Configure edges", button_style="info")
    review = widgets.Button(description="Review settings", button_style="success")

    def invalidate():
        if groups:
            review_output.clear_output(wait=True)
        groups.clear()
        review_status.value = "Settings changed. Review them again before plotting."

    def update_assignments():
        options = []
        for path, edge in assignments.items():
            label = "EXCLUDED" if edge is False else (edge if edge else "UNASSIGNED")
            options.append((f"{label} | {os.path.relpath(path, folder_state['root'])}", path))
        selection.options = options

    def folder_selected(folder):
        invalidate()
        folder_state["root"] = None
        assignments.clear()
        selection.options = ()
        settings_controls.clear()
        settings_box.children = ()
        try:
            root, paths = _scan_folder(folder)
            folder_state["root"] = root
            assignments.update((path, _suggest_edge(path)) for path in paths)
            update_assignments()
            status.value = (f"Found {len(paths)} HDF5 file(s). Review the suggested assignments; "
                            "assign or explicitly exclude every unassigned file.")
        except (OSError, ValueError) as error:
            status.value = f"<b style='color:red;'>{escape(str(error))}</b>"

    browser = browse_beamline_data(
        on_select_folder=folder_selected, on_load=lambda path: folder_selected(os.path.dirname(path)),
        title="Select folder containing edge scans", auto_display=False,
        file_button_label="Use File's Folder",
    )
    if browser is None:
        raise RuntimeError("The scan browser requires ipywidgets and IPython.")

    def assign_selected(_button):
        name = edge_name.value.strip()
        if not selection.value or not name or "\n" in name or "\r" in name:
            status.value = "<b style='color:red;'>Select scans and enter a single-line edge name.</b>"
            return
        match = re.fullmatch(r"([a-z]{1,2})[-_]([klmno](?:\d+(?:[klmno]\d+)*)?)", name, re.IGNORECASE)
        if match:
            name = f"{match.group(1).capitalize()}-{match.group(2).upper()}"
        for path in selection.value:
            assignments[path] = name
        update_assignments()
        settings_controls.clear()
        settings_box.children = ()
        invalidate()
        status.value = f"Assigned selected scans to {escape(name)}. Configure edges again."

    def exclude_selected(_button):
        if not selection.value:
            status.value = "<b style='color:red;'>Select scans to exclude.</b>"
            return
        for path in selection.value:
            assignments[path] = False
        update_assignments()
        settings_controls.clear()
        settings_box.children = ()
        invalidate()
        status.value = "Excluded selected scans. Configure edges again."

    def configure_edges(_button):
        if not assignments:
            status.value = "<b style='color:red;'>Select a folder containing scans first.</b>"
            return
        if any(edge is None for edge in assignments.values()):
            status.value = "<b style='color:red;'>Assign or exclude every UNASSIGNED scan first.</b>"
            return
        edges = sorted({edge for edge in assignments.values() if edge is not False})
        if not edges:
            status.value = "<b style='color:red;'>At least one scan must be assigned to an edge.</b>"
            return
        invalidate()
        settings_controls.clear()
        panels = []
        for edge in edges:
            panel, configuration = _edge_controls(edge, folder_state["root"], invalidate)
            panels.append(panel)
            settings_controls[edge] = configuration
        accordion = widgets.Accordion(children=panels, selected_index=None)
        for index, edge in enumerate(edges):
            accordion.set_title(index, edge)
        settings_box.children = (widgets.HTML("Expand each edge to set its I0 and ROI."), accordion, review)
        status.value = "Set the I0 and plotting options for each edge, then review the settings."

    def review_settings(_button):
        invalidate()
        try:
            snapshot = {}
            for edge, configuration in settings_controls.items():
                config = configuration()
                if config is not None:
                    config["paths"] = sorted(path for path, assigned in assignments.items() if assigned == edge)
                    snapshot[edge] = config
            if not snapshot:
                raise ValueError("Enable at least one edge.")
            groups.update(copy.deepcopy(snapshot))
            with review_output:
                review_output.clear_output(wait=True)
                for edge, group in groups.items():
                    print(f"\n{edge}: {len(group['paths'])} scan(s)")
                    for path in group["paths"]:
                        print(f"  {path}")
                    print(f"  I0: {group['i0']}")
                    print(f"  Plot: {group['plot']}")
                excluded = [path for path, assigned in assignments.items() if assigned is False]
                disabled = [edge for edge in settings_controls if edge not in groups]
                print(f"\nExcluded scans: {len(excluded)}")
                for path in excluded:
                    print(f"  {path}")
                if disabled:
                    print(f"Disabled edges: {', '.join(disabled)}")
            review_status.value = "Review the summary below, then run the plotting cell to confirm and process."
        except (OSError, ValueError, TypeError) as error:
            review_status.value = f"<b style='color:red;'>{escape(str(error))}</b>"

    assign.on_click(assign_selected)
    exclude.on_click(exclude_selected)
    configure.on_click(configure_edges)
    review.on_click(review_settings)
    display(widgets.VBox([
        browser, status,
        widgets.HTML("Suggestions are based on explicit edge tags in file or scan-folder names. "
                     "Select scans to correct their edge or exclude them."),
        selection, widgets.HBox([edge_name, assign, exclude]), configure,
        settings_box, review_status, review_output,
    ]))
    return groups
