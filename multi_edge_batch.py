"""Review, load, and plot explicitly configured edge-specific batches."""

import copy
import glob
import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from analyze_sgm_bsky_data_batch import analyze_sgm_bsky_data_batch
from plot_sgm_bsky_data import compute_modified_i0, read_csv_with_comments
from plot_sgm_bsky_data_batch import (
    _batch_spatial_mask, _plot_sgm_bsky_data_batch, get_mcc_val,
)
from sdd_calibration_utils import load_calibration


def _check_keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dictionary.")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"{label} has unknown settings: {', '.join(sorted(unknown))}.")


def _number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number.") from error
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _bool(value, label):
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be True or False.")
    return value


def _settings(i0, edge):
    _check_keys(i0, {"source", "path", "energy_column", "intensity_column",
                     "smooth_window", "constant", "energy_shift", "od"}, f"{edge} I0")
    source = i0.get("source")
    if source not in ("internal", "external"):
        raise ValueError(f"{edge}: I0 source must be 'internal' or 'external'.")
    window = i0.get("smooth_window")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int)
                               or window < 3 or window % 2 == 0):
        raise ValueError(f"{edge}: smoothing window must be an odd integer of at least 3.")
    constant = i0.get("constant")
    if constant is not None:
        _check_keys(constant, {"operation", "value"}, f"{edge} I0 constant")
        if set(constant) != {"operation", "value"}:
            raise ValueError(f"{edge}: I0 constant requires operation and value.")
    constant = constant or {}
    operation = constant.get("operation", "Add")
    if operation not in ("Add", "Multiply", "Divide"):
        raise ValueError(f"{edge}: constant operation must be Add, Multiply, or Divide.")
    constant_value = _number(constant.get("value", 0), f"{edge} I0 constant")
    if constant and operation in ("Multiply", "Divide") and constant_value == 0:
        raise ValueError(f"{edge}: multiplication or division constant cannot be zero.")
    od = i0.get("od")
    if od is not None:
        _check_keys(od, {"compound", "density", "thickness", "autoscale"}, f"{edge} I0 OD")
        if not od.get("compound"):
            raise ValueError(f"{edge}: OD requires a compound formula.")
        if "density" not in od or "thickness" not in od:
            raise ValueError(f"{edge}: OD requires density and thickness.")
    od = od or {}
    density = _number(od.get("density", 2.1), f"{edge} OD density")
    thickness = _number(od.get("thickness", 0.1), f"{edge} OD thickness")
    if density <= 0 or thickness <= 0:
        raise ValueError(f"{edge}: OD density and thickness must be positive.")
    shift = _number(i0.get("energy_shift", 0), f"{edge} I0 energy shift")
    if source == "internal" and shift:
        raise ValueError(f"{edge}: I0 energy shift is only available for external I0.")
    if source == "external":
        for key in ("path", "energy_column", "intensity_column"):
            if not isinstance(i0.get(key), str) or not i0[key].strip():
                raise ValueError(f"{edge}: external I0 requires {key}.")
        if i0["energy_column"] == i0["intensity_column"]:
            raise ValueError(f"{edge}: external I0 columns must be different.")
    return {
        "do_smooth": window is not None, "smooth_window": window or 11,
        "do_const": bool(constant), "const_op": operation, "const_val": constant_value,
        "do_shift": source == "external" and shift != 0, "shift_val": shift,
        "do_od": bool(od), "od_comp": od.get("compound", "BN"),
        "od_dens": density, "od_thick": thickness,
        "od_autoscale": _bool(od.get("autoscale", True), f"{edge} OD autoscale"),
    }


def _plot_options(edge, config):
    options = config.get("plot", {})
    _check_keys(options, {"channel_roi", "xrf_roi", "map_roi", "show_markers",
                          "use_color", "auto_element_roi", "element", "n_sigma",
                          "energy_shift", "use_calibration", "waterfall"}, f"{edge} plot")
    options = dict(options)
    for key, default in (("use_calibration", False), ("auto_element_roi", False),
                         ("waterfall", False), ("show_markers", True), ("use_color", True)):
        options[key] = _bool(options.get(key, default), f"{edge} {key}")
    if options["auto_element_roi"] and not options.get("element"):
        raise ValueError(f"{edge}: automatic ROI requires an explicit element.")
    if options.get("element") is not None and (
            not isinstance(options["element"], str) or not options["element"].strip()):
        raise ValueError(f"{edge}: element must be a nonempty element symbol.")
    if options.get("element") and not options["auto_element_roi"]:
        raise ValueError(f"{edge}: element is only used with automatic ROI.")
    if (options["auto_element_roi"] or options.get("xrf_roi") is not None) and not options["use_calibration"]:
        raise ValueError(f"{edge}: automatic or energy ROI requires SDD calibration.")
    if not options["auto_element_roi"] and options.get("channel_roi") is None and options.get("xrf_roi") is None:
        raise ValueError(f"{edge}: specify channel_roi, xrf_roi, or automatic ROI.")
    if options.get("channel_roi") is not None and options.get("xrf_roi") is not None:
        raise ValueError(f"{edge}: specify only one of channel_roi and xrf_roi.")
    for key, length in (("channel_roi", 2), ("xrf_roi", 2), ("map_roi", 4)):
        if options.get(key) is not None:
            values = options[key]
            if not isinstance(values, (list, tuple)) or len(values) != length:
                raise ValueError(f"{edge}: {key} must contain {length} values.")
            values = [_number(v, f"{edge} {key}") for v in values]
            if key == "channel_roi":
                if any(v != int(v) or not 0 <= v <= 255 for v in values):
                    raise ValueError(f"{edge}: channel ROI must use integer channels 0-255.")
                values = [int(v) for v in values]
            if (values[0] > values[1] or (key != "channel_roi" and values[0] == values[1])
                    or (key == "map_roi" and values[2] >= values[3])):
                raise ValueError(f"{edge}: {key} bounds must be in increasing order.")
            options[key] = values
    options["energy_shift"] = _number(options.get("energy_shift", 0), f"{edge} energy shift")
    options["n_sigma"] = _number(options.get("n_sigma", 2), f"{edge} n_sigma")
    if options["n_sigma"] <= 0:
        raise ValueError(f"{edge}: n_sigma must be positive.")
    return options


def preview_multi_edge_batches(root, edges):
    """Print assignments and return a snapshot for a subsequent processing cell."""
    root = os.fspath(root)
    if not isinstance(root, str) or not root.strip():
        raise ValueError("Provide a nonempty scan root.")
    root = os.path.realpath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise ValueError(f"Scan root is not a directory: {root}")
    if not isinstance(edges, dict) or not edges:
        raise ValueError("Configure at least one edge.")
    groups, assigned = {}, {}
    for edge, config in edges.items():
        if not isinstance(edge, str) or not edge.strip() or "\n" in edge or "\r" in edge:
            raise ValueError("Each edge needs a nonempty, single-line name.")
        _check_keys(config, {"enabled", "patterns", "i0", "plot"}, edge)
        if not _bool(config.get("enabled", True), f"{edge} enabled"):
            print(f"{edge}: disabled")
            continue
        patterns = config.get("patterns")
        if not isinstance(patterns, (list, tuple)) or not patterns:
            raise ValueError(f"{edge}: provide a nonempty list of filename patterns.")
        settings = _settings(config.get("i0"), edge)
        options = _plot_options(edge, config)
        found = set()
        for pattern in patterns:
            if (not isinstance(pattern, str) or not pattern.strip() or os.path.isabs(pattern)
                    or ".." in pattern.replace("\\", "/").split("/")):
                raise ValueError(f"{edge}: patterns must be relative to the scan root without '..'.")
            for path in glob.iglob(os.path.join(root, pattern), recursive=True):
                if not os.path.isfile(path) or not path.lower().endswith(".h5"):
                    continue
                path = os.path.realpath(path)
                if os.path.commonpath([root, path]) != root:
                    raise ValueError(f"{edge}: matched file is outside the scan root: {path}")
                found.add(path)
        if not found:
            raise ValueError(f"{edge}: no HDF5 scans matched its patterns under {root}.")
        for path in sorted(found):
            if path in assigned:
                raise ValueError(f"Scan matches both {assigned[path]} and {edge}: {path}")
            assigned[path] = edge
        groups[edge] = {"paths": sorted(found), "i0": copy.deepcopy(config["i0"]),
                        "settings": settings, "plot": options}
    if not groups:
        raise ValueError("No edges are enabled.")
    print(f"Scan root: {root}")
    for edge, group in groups.items():
        print(f"\n{edge}: {len(group['paths'])} scan(s), I0: {group['i0']['source']}")
        print(f"  I0 settings: {group['i0']}")
        print(f"  Plot settings: {group['plot']}")
        for path in group["paths"]:
            print(f"  {path}")
    unmatched = []
    def walk_error(error):
        raise error
    for folder, dirs, files in os.walk(root, onerror=walk_error):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        for name in files:
            path = os.path.realpath(os.path.join(folder, name))
            if not name.startswith(".") and name.lower().endswith(".h5") and path not in assigned:
                unmatched.append(path)
    print(f"\nUnassigned HDF5 files: {len(unmatched)}")
    for path in sorted(unmatched):
        print(f"  {path}")
    print("\nReview these assignments and settings before running the processing cell.")
    return groups


def _processed_i0(edge, x, y, settings, allow_gaps=False):
    if (len(x) < 2 or len(x) != len(y) or not np.all(np.isfinite(x))
            or np.any(np.isinf(y)) or (not allow_gaps and not np.all(np.isfinite(y)))):
        raise ValueError(f"{edge}: I0 requires at least two finite energy and intensity values.")
    if np.count_nonzero(np.isfinite(y)) < 2:
        raise ValueError(f"{edge}: I0 requires at least two available intensity values.")
    if settings["do_smooth"] and settings["smooth_window"] > len(y):
        raise ValueError(f"{edge}: smoothing window exceeds the I0 curve length.")
    processed, od, descriptions, extra = compute_modified_i0(x, y, **settings)
    if settings["do_smooth"] and not any(item.startswith("Smoothed w=") for item in descriptions):
        raise ValueError(f"{edge}: I0 smoothing failed.")
    if settings["do_od"] and od is None:
        raise ValueError(f"{edge}: I0 optical density calculation failed.")
    finite = np.isfinite(processed)
    expected_gaps = np.isnan(y)
    if allow_gaps and settings["do_smooth"]:
        expected_gaps = np.isnan(savgol_filter(y, window_length=settings["smooth_window"], polyorder=2))
    if (np.any(np.isinf(processed)) or not np.any(finite)
            or np.any(np.isnan(processed) & ~expected_gaps)
            or (not allow_gaps and not np.all(finite)) or np.any(processed[finite] <= 0)):
        raise ValueError(f"{edge}: processed I0 must be finite and positive.")
    if allow_gaps and settings["do_smooth"] and np.count_nonzero(~finite) > np.count_nonzero(~np.isfinite(y)):
        print(f"  [Warning] {edge}: smoothing expanded I0 gaps to neighboring energies; no values were interpolated.")
    return processed, extra


def _prepare_edge(edge, group, packs):
    options, i0, settings = group["plot"], group["i0"], group["settings"]
    calibration = copy.deepcopy(load_calibration()) if options["use_calibration"] else {}
    if options["use_calibration"]:
        detectors = {det for pack in packs for det in pack.get("sdd_files", {})}
        if not detectors:
            raise ValueError(f"{edge}: no SDD detectors are available for calibration.")
        for detector in detectors:
            params = calibration.get(detector, {}) if calibration else {}
            try:
                gain, offset = float(params["gain"]), float(params["offset"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{edge}: missing calibration for {detector}.") from error
            if not np.isfinite(gain) or gain <= 0 or not np.isfinite(offset):
                raise ValueError(f"{edge}: invalid calibration for {detector}.")
            calibration[detector]["gain"] = gain
            calibration[detector]["offset"] = offset
    curves, mcc_values, sdd_gaps = [], [], []
    for pack in packs:
        energies = np.asarray(sorted(pack.get("energies", [])), dtype=float)
        if len(energies) <= 2 or not np.all(np.isfinite(energies)):
            raise ValueError(f"{edge}: {pack.get('scan_name', 'scan')} is not a valid multi-energy stack.")
        mask = _batch_spatial_mask(pack, options.get("map_roi"), full_coordinates=True)
        if not mask.size or not np.any(mask):
            raise ValueError(f"{edge}: the selected map ROI has no pixels in {pack.get('scan_name', 'scan')}.")
        gaps = set()
        for detector, files in pack.get("sdd_files", {}).items():
            for energy in energies:
                path = files.get(energy)
                if not path or not os.path.isfile(path):
                    reason = "file is missing"
                else:
                    size = os.path.getsize(path)
                    reason = (f"{size // 1024} of {mask.size} points, with {size % 1024} extra bytes"
                              if size % 1024 or size < mask.size * 1024 else None)
                if reason:
                    gaps.add((detector, energy))
                    print(f"  [Warning] {edge}: {detector} at {energy} eV in {pack.get('scan_name', 'scan')}: {reason}; using a gap because missing positions are unknown.")
        sdd_gaps.append(gaps)
        channels = {1: [], 4: []}
        for energy in energies:
            for channel in (1, 4):
                value = get_mcc_val(pack, energy, channel, mask, strict=True,
                                    incomplete_as_nan=True, warn=True)
                channels[channel].append(value)
        channels = {channel: np.asarray(values) for channel, values in channels.items()}
        mcc_values.append(channels)
        curves.append((pack, energies, channels[1]))
    use_internal = i0["source"] == "internal"
    external_xy = (None, None)
    label = "Au Mesh I0 (mcc1)"
    internal_i0_values = []
    if use_internal:
        for pack, energies, values in curves:
            processed, extra = _processed_i0(edge, energies + options["energy_shift"], values, settings, allow_gaps=True)
            internal_i0_values.append(processed)
        label += extra
    else:
        frame = read_csv_with_comments(i0["path"])
        frame.columns = frame.columns.str.strip()
        if not frame.columns.is_unique or any(col not in frame.columns for col in (i0["energy_column"], i0["intensity_column"])):
            raise ValueError(f"{edge}: external I0 columns are missing or not unique in {i0['path']}.")
        x = pd.to_numeric(frame[i0["energy_column"]], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(frame[i0["intensity_column"]], errors="coerce").to_numpy(dtype=float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        if len(x) < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
            raise ValueError(f"{edge}: external I0 energies must be finite and distinct.")
        y, extra = _processed_i0(edge, x, y, settings)
        x = x + settings["shift_val"]
        for pack, energies, _ in curves:
            shifted = energies + options["energy_shift"]
            if shifted.min() < x[0] - 1e-9 or shifted.max() > x[-1] + 1e-9:
                raise ValueError(f"{edge}: external I0 does not cover the energy range of {pack.get('scan_name', 'scan')}.")
        external_xy = (x, y)
        label = f"External: {os.path.basename(i0['path'])} [{i0['intensity_column']}]{extra}"
    return {
        "use_calibration": options["use_calibration"], "calib_data": calibration,
        "use_internal": use_internal, "external_xy": external_xy,
        "i0_settings": settings if use_internal else None, "i0_source_label": label,
        "mcc_values": mcc_values, "internal_i0_values": internal_i0_values, "sdd_gaps": sdd_gaps,
        "apply_waterfall": options["waterfall"], "edge_label": edge,
        "strict_auto_roi": True, "strict_multi_edge": True,
    }


def process_multi_edge_batches(groups):
    """Load reviewed scans and display a separate batch dashboard for each edge."""
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Review the multi-edge setup before processing.")
    prepared = []
    for edge, group in groups.items():
        print(f"\nLoading {edge}...")
        packs = analyze_sgm_bsky_data_batch(group["paths"], strict=True)
        config = _prepare_edge(edge, group, packs)
        prepared.append((edge, group["plot"], packs, config))
    for edge, options, packs, config in prepared:
        print(f"\n=== {edge}: batch plots ===")
        was_interactive = plt.isinteractive()
        try:
            _plot_sgm_bsky_data_batch(
                packs, channel_roi=options.get("channel_roi"), xrf_roi=options.get("xrf_roi"),
                map_roi=options.get("map_roi"), show_markers=options["show_markers"],
                use_color=options["use_color"], auto_element_roi=options["auto_element_roi"],
                element=options.get("element"), n_sigma=options["n_sigma"],
                energy_shift=options["energy_shift"], hpc_config=config,
            )
        except Exception:
            plt.interactive(was_interactive)
            raise


def confirm_and_process_multi_edge_batches(groups):
    """Require a notebook confirmation after reviewing the assignment snapshot."""
    import ipywidgets as widgets
    from IPython.display import display

    if not isinstance(groups, dict) or not groups:
        raise ValueError("Review the multi-edge setup before processing.")
    button = widgets.Button(description="Confirm and process edges", button_style="success")
    status = widgets.HTML("Review the assignments and settings above before confirming.")
    output = widgets.Output()

    def run(button):
        button.disabled = True
        status.value = "Loading and plotting edge batches..."
        with output:
            try:
                process_multi_edge_batches(groups)
                status.value = "Edge batches are ready. Save CSVs separately in each dashboard."
            except Exception:
                status.value = "<b style='color:red;'>Processing failed; see the error below.</b>"
                traceback.print_exc()
                button.disabled = False

    button.on_click(run)
    display(widgets.VBox([status, button, output]))
