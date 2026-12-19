import numpy as np
from legacy_sgm_sources import read_sdd_source, sdd_source_exists
import h5py
import sys
import os
import hashlib
try:
    import tkinter as tk
    from tkinter import messagebox, simpledialog, filedialog
except (ImportError, ModuleNotFoundError):
    tk = None
    messagebox = None
    simpledialog = None
    filedialog = None
from analyze_sgm_bsky_data import analyze_sgm_bsky_data, get_sdd_label
from alignment_utils import (
    safe_filedialog_call, format_num_val, HAS_GUI,
    safe_messagebox_askyesno, safe_simpledialog_askstring, get_safe_save_path
)


def _windows_path_length(path):
    return len(os.path.abspath(path).encode("utf-16-le")) // 2


def pymca_default_filename(source_path, directory, suffix, fallback):
    base = os.path.splitext(os.path.basename(source_path))[0] if source_path else fallback
    filename = base + suffix
    longest_suffix = "_Elemental_PyMca.h5"
    if os.name != 'nt' or _windows_path_length(os.path.join(directory, base + longest_suffix)) <= 251:
        return filename

    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:8]
    available = 250 - _windows_path_length(directory) - len(longest_suffix)
    prefix_budget = max(0, available - len(digest) - 1)
    prefix = ""
    for char in base:
        if len((prefix + char).encode("utf-16-le")) // 2 > prefix_budget:
            break
        prefix += char
    short_base = f"{prefix.rstrip(' ._')}_{digest}" if prefix.rstrip(' ._') else f"pymca_{digest}"
    return short_base + suffix


def validate_pymca_output_path(path):
    if os.name == 'nt' and _windows_path_length(path) > 259:
        raise ValueError("PyMca cannot reliably open this Windows path because it exceeds 259 characters. "
                         "Choose a shorter output folder or filename.")


def get_user_file_action(filename, output_path):
    """
    Pops up a GUI dialog to ask the user for action if a file exists.
    Returns 'overwrite', 'rename', 'skip', or None (if dialog is closed).
    """
    if not HAS_GUI or tk is None or messagebox is None:
        # In headless environment, auto-increment to prevent overwriting or hanging
        new_path = get_safe_save_path(os.path.dirname(output_path), filename)
        if new_path != output_path:
            return ('rename', new_path)
        return 'overwrite'

    try:
        root = tk.Tk()
        root.withdraw() # Hide the main window
        root.attributes('-topmost', True) # Try to bring the window to the front
    except Exception:
        root = None

    action = None
    msg = f"The file '{filename}' already exists.\n\nDo you want to overwrite it?"
    try:
        response = messagebox.askyesnocancel("File Exists", msg) if messagebox else True
    except Exception:
        response = True

    if response is True: # Yes (Overwrite)
        action = 'overwrite'
    elif response is False: # No (Rename)
        new_filename = simpledialog.askstring("Rename File", "Enter new filename:", initialvalue=filename, parent=root) if (simpledialog and root) else None
        if new_filename:
            if not new_filename.lower().endswith(('.h5', '.hdf5')):
                new_filename += '.h5'
            action = ('rename', os.path.join(os.path.dirname(output_path), new_filename))
        else: # User cancelled rename dialog
            action = 'skip'
    else: # Cancel (or dialog closed)
        action = 'skip'
    
    if root:
        try:
            root.destroy() # Clean up the Tkinter window
        except Exception:
            pass
    return action

def read_csv_with_comments(filepath):
    import re
    import pandas as pd
    
    comment_lines = []
    first_data_line = None
    delimiter = ','
    
    with open(filepath, 'r') as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            if line_str.startswith('#'):
                comment_lines.append(line_str)
            else:
                first_data_line = line_str
                break
                
    if not first_data_line:
        return pd.read_csv(filepath, comment='#')
        
    if '\t' in first_data_line:
        delimiter = '\t'
    elif ',' in first_data_line:
        delimiter = ','
    else:
        comma_count = first_data_line.count(',')
        tab_count = first_data_line.count('\t')
        space_count = first_data_line.count(' ')
        if tab_count > comma_count:
            delimiter = '\t'
        elif comma_count == 0 and space_count > 0:
            delimiter = None
        else:
            delimiter = ','
            
    if delimiter is None:
        data_cols = first_data_line.split()
    else:
        data_cols = [x.strip() for x in first_data_line.split(delimiter)]
    num_cols = len(data_cols)
    
    column_names = [None] * num_cols
    col_pattern = re.compile(r'#\s*Column\s+(\d+)\s*:\s*(.*)', re.IGNORECASE)
    has_column_meta = False
    
    for line in comment_lines:
        match = col_pattern.match(line)
        if match:
            col_idx = int(match.group(1))
            col_name = match.group(2).strip()
            if 1 <= col_idx <= num_cols:
                column_names[col_idx - 1] = col_name
                has_column_meta = True
                
    if has_column_meta:
        for idx in range(num_cols):
            if column_names[idx] is None:
                column_names[idx] = f"Column_{idx + 1}"
        df = pd.read_csv(filepath, comment='#', sep=delimiter if delimiter else r'\s+', header=None, names=column_names, engine='python' if delimiter is None else None)
        return df

    for line in reversed(comment_lines):
        cleaned = line.lstrip('#').strip()
        if delimiter is None:
            fields = cleaned.split()
        else:
            fields = [f.strip() for f in cleaned.split(delimiter)]
        if len(fields) == num_cols:
            is_header = False
            for f in fields:
                try:
                    float(f)
                except ValueError:
                    is_header = True
                    break
            if is_header:
                df = pd.read_csv(filepath, comment='#', sep=delimiter if delimiter else r'\s+', header=None, names=fields, engine='python' if delimiter is None else None)
                return df
                
    return pd.read_csv(filepath, comment='#', sep=delimiter if delimiter else r'\s+', engine='python' if delimiter is None else None)

def load_external_i0(i0_path, target_energies):
    """
    Loads an external I0 CSV file and interpolates it to match target energies.
    Expects CSV with columns like 'Energy' and 'I0' or 'Intensity'.
    """
    try:
        import pandas as pd
        df = read_csv_with_comments(i0_path)
        # Try to find energy and intensity columns
        e_col = next((c for c in df.columns if 'energy' in c.lower()), df.columns[0])
        i_col = next((c for c in df.columns if any(k in c.lower() for k in ['i0', 'intensity', 'norm', 'tey'])), df.columns[1])
        
        src_e = df[e_col].values
        src_i = df[i_col].values
        
        # Interpolate to target energies
        # use np.interp for basic linear interpolation
        interp_i0 = np.interp(target_energies, src_e, src_i)
        return interp_i0
    except Exception as e:
        print(f"Error loading external I0 from {i0_path}: {e}", file=sys.stderr)
        return None

def _get_export_i0(path_pack, energies, mask, external_i0_path):
    values = path_pack.get('ext_i0_values')
    source = "Internal (mcc1 / Au Mesh)"
    if values is not None:
        source = path_pack.get('i0_source', 'External')
    elif external_i0_path:
        if not os.path.exists(external_i0_path):
            raise ValueError(f"External I0 file not found: {external_i0_path}")
        values = load_external_i0(external_i0_path, energies)
        source = f"External: {os.path.basename(external_i0_path)}"
    else:
        mcc_maps = path_pack.get('mcc_maps', {}).get('mcc1')
        mcc_data = path_pack.get('mcc_data', {})
        if mcc_maps is not None:
            maps = np.asarray(mcc_maps, dtype=float)
            if maps.ndim != 2 or maps.shape[1] > len(mask):
                raise ValueError("Internal I0 maps do not match the scan pixels.")
            selected = mask[:maps.shape[1]]
            if not np.any(selected):
                raise ValueError("No internal I0 pixels are available in the export ROI.")
            values = maps[:, selected].mean(axis=1)
        elif mcc_data.get('mcc1') is not None:
            values = mcc_data['mcc1']
        else:
            channels = path_pack.get('mcc_channel_names', [])
            mcc1_idx = next(
                (index for index, name in enumerate(channels)
                 if str(name).lower().strip() in ('ch1', 'mcc1', '1')), None,
            )
            if mcc1_idx is not None:
                means = []
                for energy in energies:
                    table = mcc_data.get(energy)
                    if table is None or np.asarray(table).size == 0:
                        means.append(np.nan)
                        continue
                    table = np.asarray(table)
                    if table.ndim == 1:
                        column = table if len(channels) == 1 else table[mcc1_idx:mcc1_idx + 1]
                    else:
                        column = table[:, mcc1_idx]
                    selected = mask[:len(column)]
                    means.append(column[selected].mean() if np.any(selected) else np.nan)
                values = means
    if values is None:
        raise ValueError("No I0 is available for normalized export. Select raw export instead.")
    values = np.asarray(values, dtype=float)
    if values.shape != (len(energies),) or not np.all(np.isfinite(values)) or not np.any(values):
        raise ValueError("I0 must contain a usable finite value for every energy. Select raw export or correct the I0 data.")
    values = np.abs(values)
    if np.any(values == 0):
        print("    -> Warning: Zero I0 values use a unity divisor at those energy steps.", file=sys.stderr)
    values = np.where(values <= 0, 1.0, values)
    print(f"    -> Using I0 for normalization: {source}")
    return values, source


def save_pymca_stack_h5(path_pack, output_path=None, channel_roi=None, xrf_roi=None, map_roi=None, external_i0_path=None, normalize=True):
    """
    Export ROI-summed XANES stacks (Y, X, Energy) for PyMca and PCA/CA.
    Normalize by the selected I0 by default; normalize=False exports raw intensities.
    """
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be True (I0-normalized) or False (raw).")
    if not path_pack or not path_pack.get('sdd_files'):
        print("Error: Could not retrieve data paths or no SDD files found.", file=sys.stderr)
        return

    # --- Determine the final save path with user interaction ---
    final_save_path = output_path
    
    # If no output path is provided, or if we want to give the user the chance to rename/pick folder
    if not final_save_path:
        # Get source folder from path_pack (h5_file_path is stored there in analyze_sgm_bsky_data)
        h5_src = path_pack.get('h5_file_path', '')
        initial_dir = path_pack.get('save_dir') if path_pack.get('save_dir') and path_pack.get('save_dir') != 'N/A' else (os.path.dirname(h5_src) if h5_src else os.getcwd())
        if initial_dir:
            os.makedirs(initial_dir, exist_ok=True)
        suffix = "_PCA-CA.h5" if normalize else "_Raw_PCA-CA.h5"
        initial_name = (pymca_default_filename(h5_src, initial_dir, suffix, "pca_ca_stack")
                        if h5_src else ("pca_ca_stack.h5" if normalize else "raw_pca_ca_stack.h5"))
        
        func = getattr(filedialog, 'asksaveasfilename', 'asksaveasfilename') if filedialog else 'asksaveasfilename'
        final_save_path = safe_filedialog_call(
            func,
            title=f"Save {'I0-normalized' if normalize else 'Raw'} XANES Stack for PCA/CA",
            initialdir=initial_dir,
            initialfile=initial_name,
            defaultextension=".h5",
            filetypes=[("HDF5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if not final_save_path:
            final_save_path = get_safe_save_path(initial_dir, initial_name)

    if not final_save_path:
        print("    -> Save operation cancelled.")
        return None

    validate_pymca_output_path(final_save_path)

    # --- Check if file exists and prompt user (only if not already handled by filedialog) ---
    # Note: asksaveasfilename already handles the overwrite prompt, but we keep this for CLI safety
    if os.path.exists(final_save_path):
        if not HAS_GUI:
            safe_final = get_safe_save_path(os.path.dirname(final_save_path), os.path.basename(final_save_path))
            if safe_final != final_save_path:
                print(f"    -> [SAFE SAVE] File exists; auto-incremented to: {os.path.basename(safe_final)}")
                final_save_path = safe_final
        elif final_save_path == output_path:
            action = get_user_file_action(os.path.basename(final_save_path), final_save_path)
            if action == 'overwrite':
                print(f"    -> Overwriting {os.path.basename(final_save_path)}.")
            elif action == 'skip':
                print(f"    -> Skipping save operation for {os.path.basename(final_save_path)}.")
                return
            elif isinstance(action, tuple) and action[0] == 'rename':
                final_save_path = action[1]
                print(f"    -> Saving as {os.path.basename(final_save_path)}.")
            else:
                print("    -> Save operation cancelled.")
                return

    validate_pymca_output_path(final_save_path)

    x_raw = path_pack.get('x', np.array([]))
    y_raw = path_pack.get('y', np.array([]))
    if x_raw.size == 0 or y_raw.size == 0:
        print("Error: Coordinate data not found.", file=sys.stderr)
        return

    # --- Alignment and Trim Extraction ---
    roll_shift = path_pack.get('roll_shift', 0)
    x_trim = path_pack.get('x_trim', 0.0)
    y_trim = path_pack.get('y_trim', 0.0)
    
    if roll_shift != 0:
        print(f"    -> Applying Roll Shift: {roll_shift}")
    if x_trim > 0 or y_trim > 0:
        print(f"    -> Applying Spatial Trim: X={x_trim}, Y={y_trim}")
        
    # --- SDD Energy Calibration ---
    if xrf_roi is not None:
        path_pack['xrf_roi'] = xrf_roi
        path_pack['energy_roi'] = xrf_roi
        path_pack['use_sdd_calib'] = True

    use_sdd_calib = path_pack.get('use_sdd_calib', False)
    energy_roi = path_pack.get('energy_roi', xrf_roi)
    sdd_calib_data = path_pack.get('sdd_calib_data', None)
    if energy_roi is not None:
        use_sdd_calib = True
        print(f"    -> SDD Calibration is ACTIVE. Energy ROI (xrf_roi): {energy_roi}")
        
    # --- Spatial Masking (ROI + Trim) ---
    # Calculate full scan bounds first (needed for trim and fallback)
    x_min_full, x_max_full = np.min(x_raw), np.max(x_raw)
    y_min_full, y_max_full = np.min(y_raw), np.max(y_raw)

    # Get map_roi from argument, then path_pack, then fall back to full scan range
    if map_roi is None:
        map_roi = path_pack.get('map_roi')

    if map_roi:
        x1_req, x2_req = sorted([map_roi[0], map_roi[1]])
        y1_req, y2_req = sorted([map_roi[2], map_roi[3]])
        print(f"    -> Using map_roi: X=[{x1_req:.3f}, {x2_req:.3f}], Y=[{y1_req:.3f}, {y2_req:.3f}]")
    else:
        x1_req, x2_req = x_min_full, x_max_full
        y1_req, y2_req = y_min_full, y_max_full
        print(f"    -> No map_roi provided; using full scan range.")

    if channel_roi is None:
        channel_roi = path_pack.get('channel_roi', (0, 255))
        print(f"    -> Inherited channel_roi from context: {channel_roi}")
    else:
        print(f"    -> Using provided channel_roi: {channel_roi}")

    # Trim the effective area based on x_trim/y_trim from alignment
    eb_x1, eb_x2 = x_min_full + x_trim, x_max_full - x_trim
    eb_y1, eb_y2 = y_min_full + y_trim, y_max_full - y_trim
    
    # Final ROI is intersection of requested map_roi and the alignment valid area
    final_x1 = max(x1_req, eb_x1)
    final_x2 = min(x2_req, eb_x2)
    final_y1 = max(y1_req, eb_y1)
    final_y2 = min(y2_req, eb_y2)
    
    print(f"    -> Target Export ROI: X=[{final_x1:.3f}, {final_x2:.3f}], Y=[{final_y1:.3f}, {final_y2:.3f}]")
    
    mask = (x_raw >= final_x1) & (x_raw <= final_x2) & (y_raw >= final_y1) & (y_raw <= final_y2)
    valid_points = np.where(mask)[0]
    
    if valid_points.size == 0:
        print("Error: No data points found within the specified ROI and trim boundaries.", file=sys.stderr)
        return
        
    x_filtered = x_raw[mask]
    y_filtered = y_raw[mask]

    all_energies = np.array(sorted(path_pack['energies']))
    detector_names = sorted(path_pack['sdd_files'].keys())
    scan_name = path_pack.get('scan_name', 'stack_scan')
    
    # --- Grid Determination (on filtered data) ---
    dx = np.abs(np.diff(x_filtered))
    valid_dx = dx[dx > 1e-5]
    step_x = np.median(valid_dx) if valid_dx.size > 0 else 1.0
    
    dy = np.abs(np.diff(y_filtered))
    valid_dy = dy[dy > 1e-5]
    step_y = np.median(valid_dy) if valid_dy.size > 0 else 1.0
    
    min_xf, max_xf = np.min(x_filtered), np.max(x_filtered)
    min_yf, max_yf = np.min(y_filtered), np.max(y_filtered)
    
    nx = int(np.round((max_xf - min_xf) / step_x)) + 1
    ny = int(np.round((max_yf - min_yf) / step_y)) + 1
    
    # Re-calculate indices relative to filtered bounds
    ix = np.round((x_raw - min_xf) / step_x).astype(int)
    iy = np.round((y_raw - min_yf) / step_y).astype(int)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    # --- Pre-allocate 3D Stacks (Y, X, Energy) ---
    num_energies = len(all_energies)
    detector_stacks = {det: np.zeros((ny, nx, num_energies), dtype=np.float32) for det in detector_names}
    sum_stack = np.zeros((ny, nx, num_energies), dtype=np.float32)

    i0_values = None
    i0_source = "None"
    if normalize:
        try:
            i0_values, i0_source = _get_export_i0(path_pack, all_energies, mask, external_i0_path)
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return None
    else:
        print("    -> Raw XANES export: I0 division is not applied.")

    # Retain the active incident-energy calibration for either export mode.
    energy_source = i0_source if normalize else path_pack.get('i0_source', 'Internal')
    energy_shift = 0.0
    if path_pack.get('i0_calib_enabled') and energy_source not in ('None', 'Unknown') and "Internal" not in energy_source and "mcc" not in energy_source.lower():
        energy_shift = path_pack.get('i0_energy_shift', 0.0)
    if normalize and energy_shift:
        i0_source += f" (Energy Shifted by {energy_shift:+.2f} eV)"

    # --- Create HDF5 File ---
    try:
        if not isinstance(final_save_path, (str, bytes, os.PathLike)):
            print(f"Error: output_path must be a string or path-like object, got {type(final_save_path)}: {final_save_path}", file=sys.stderr)
            return

        os.makedirs(os.path.dirname(os.path.abspath(final_save_path)), exist_ok=True)
        with h5py.File(final_save_path, 'w') as f:
            f.attrs['NX_class'] = 'NXroot'
            f.attrs['default'] = 'entry/measurement'
            f.attrs['creator'] = 'save_pymca_stack_h5.py'
            
            # Create the single Nexus-compliant Entry
            entry = f.create_group('entry')
            entry.attrs['NX_class'] = 'NXentry'
            entry.attrs['default'] = 'measurement'
            entry.attrs['exit_slit_gap'] = path_pack.get('exit_slit_gap', 'N/A') # Placeholder for future data
            entry.create_dataset('title', data=f"{scan_name} Multi-Detector Stack")


            measurement = entry.create_group('measurement')
            measurement.attrs['NX_class'] = 'NXdata'
            measurement.attrs['signal'] = 'average' # Default to the Average of all detectors
            
            # Define Axes
            measurement.attrs['axes'] = [b'y', b'x', b'energy']
            measurement.attrs['y_indices'] = np.array([0], dtype=np.int32)
            measurement.attrs['x_indices'] = np.array([1], dtype=np.int32)
            measurement.attrs['energy_indices'] = np.array([2], dtype=np.int32)

            # Create Axes datasets (shared by all stacks)
            x_axis = np.linspace(min_xf, max_xf, nx).astype(np.float32)
            y_axis = np.linspace(max_yf, min_yf, ny).astype(np.float32)
            
            y_ds = measurement.create_dataset('y', data=y_axis)
            y_ds.attrs['units'] = 'mm'
            y_ds.attrs['long_name'] = 'Y'
            y_ds.attrs['axis'] = 1 
            
            x_ds = measurement.create_dataset('x', data=x_axis)
            x_ds.attrs['units'] = 'mm'
            x_ds.attrs['long_name'] = 'X'
            x_ds.attrs['axis'] = 2
            
            # Final Energy Axis
            final_energies = all_energies.astype(np.float32)
            final_energies += energy_shift
            
            en_ds = measurement.create_dataset('energy', data=final_energies)
            en_ds.attrs['units'] = 'eV'
            en_ds.attrs['long_name'] = 'Energy (eV)'
            en_ds.attrs['axis'] = 3 
            
            if i0_values is not None:
                measurement.create_dataset('i0', data=i0_values.astype(np.float32))

            # Store ROI and I0 metadata
            measurement.attrs['channel_roi'] = channel_roi
            ipfy_val = path_pack.get('ipfy_mode', False)
            measurement.attrs['ipfy_mode'] = ipfy_val
            if ipfy_val:
                print(f"    -> [IPFY] IPFY Mode FLAG saved to HDF5 metadata: True")
            measurement.attrs['i0_source'] = i0_source
            measurement.attrs['normalized'] = "Yes" if normalize else "No"
            measurement.attrs['xanes_export_mode'] = "normalized" if normalize else "raw"
            measurement.attrs['incident_energy_shift_ev'] = energy_shift

            # --- Metadata Group ---
            meta_group = f.create_group('stack_metadata')
            
            # Recalculate Energy Regions based on the actual energies being saved
            energy_regions = "N/A"
            try:
                from analyze_sgm_bsky_data import detect_energy_regions
                energy_regions = detect_energy_regions(all_energies)
            except Exception:
                pass

            meta_keys = ['scan_name', 'scan_type', 'project', 'date', 'beamline', 'grating', 'harmonic', 'strip', 
                         'polarization', 'exit_slit_gap', 'coordinates', 'xps_z', 
                         'time_per_map']
            for key in meta_keys:
                if key in path_pack:
                    val = path_pack[key]
                    if val is None or str(val).strip() in ('N/A', 'None', ''):
                        continue
                    if key in ('exit_slit_gap', 'xps_z'):
                        val = format_num_val(val)
                    meta_group.attrs[key] = str(val)
            
            # Add processing metadata
            meta_group.attrs['facility'] = "Canadian Light Source (CLS)"
            if 'beamline' not in meta_group.attrs or meta_group.attrs['beamline'] in ('N/A', 'None', '', 'SGM'):
                meta_group.attrs['beamline'] = "Spherical Grating Monochromator (SGM) (11ID-1)"
            meta_group.attrs['Energy Regions'] = energy_regions
            meta_group.attrs['i0_source'] = i0_source
            meta_group.attrs['nx'] = nx
            meta_group.attrs['ny'] = ny
            meta_group.attrs['normalized'] = "Yes" if normalize else "No"
            meta_group.attrs['xanes_export_mode'] = "normalized" if normalize else "raw"
            meta_group.attrs['incident_energy_shift_ev'] = energy_shift
            meta_group.attrs['roll_shift'] = roll_shift
            meta_group.attrs['x_trim'] = x_trim
            meta_group.attrs['y_trim'] = y_trim

            # SDD Calibration metadata
            use_calib = path_pack.get('use_sdd_calib', False)
            meta_group.attrs['sdd_calibration_enabled'] = "Yes" if use_calib else "No"
            if use_calib:
                calib_d = path_pack.get('sdd_calib_data', {})
                meta_calib = calib_d.get('_metadata', {}) if calib_d else {}
                meta_group.attrs['sdd_calibration_file'] = "sdd_calibration.json"
                meta_group.attrs['sdd_calibration_scan_used'] = str(meta_calib.get('scan_used', 'N/A'))
                edges = meta_calib.get('edges_used', 'N/A')
                if isinstance(edges, list):
                    edges = ", ".join(edges)
                meta_group.attrs['sdd_calibration_edges_used'] = str(edges)
                if 'last_updated' in meta_calib:
                    meta_group.attrs['sdd_calibration_date'] = str(meta_calib['last_updated'])

            # Auto Element ROI metadata
            auto_roi_meta = path_pack.get('auto_element_roi_info')
            if auto_roi_meta:
                meta_group.attrs['auto_element_roi_enabled'] = "Yes"
                meta_group.attrs['auto_element'] = str(auto_roi_meta.get('element', 'N/A'))
                meta_group.attrs['auto_element_edge'] = str(auto_roi_meta.get('edge', 'N/A'))
                th_e = auto_roi_meta.get('theoretical_ev')
                if th_e is not None:
                    meta_group.attrs['theoretical_emission_energy_ev'] = float(th_e)
                fit_d = auto_roi_meta.get('fit_details', {})
                if 'peak_center_ev' in fit_d:
                    meta_group.attrs['fitted_peak_center_ev'] = float(fit_d['peak_center_ev'])
                if 'fwhm_ev' in fit_d:
                    meta_group.attrs['fitted_fwhm_ev'] = float(fit_d['fwhm_ev'])
                if 'sigma_ev' in fit_d:
                    meta_group.attrs['fitted_sigma_ev'] = float(fit_d['sigma_ev'])
                n_sig = auto_roi_meta.get('n_sigma')
                if n_sig is not None:
                    meta_group.attrs['roi_n_sigma'] = float(n_sig)
                roi_bounds = auto_roi_meta.get('xrf_roi', ())
                if len(roi_bounds) == 2:
                    meta_group.attrs['xrf_roi_min_ev'] = float(roi_bounds[0])
                    meta_group.attrs['xrf_roi_max_ev'] = float(roi_bounds[1])
                meta_group.attrs['auto_element_fit_success'] = "Yes" if fit_d.get('fit_success') else "No"
            else:
                meta_group.attrs['auto_element_roi_enabled'] = "No"

            # Iterate through energies to populate the stacks
            print(f"Processing {num_energies} energy steps for {len(detector_names)} detectors...")
            
            for en_idx, energy in enumerate(all_energies):
                # Total summed grid for this energy (for sum/average)
                total_sum_grid = np.zeros((ny, nx), dtype=np.float32)
                
                for det_name in detector_names:
                    sdd_filepath = path_pack['sdd_files'][det_name].get(energy)
                    
                    if not sdd_filepath or not sdd_source_exists(sdd_filepath):
                        continue
                        
                    try:
                        data_1d = read_sdd_source(sdd_filepath).reshape(-1)
                        n_spec = len(data_1d) // 256
                        
                        if n_spec == 0:
                            continue
                            
                        limit = min(n_spec, len(ix))
                        spectra = data_1d[:limit*256].reshape((limit, 256))
                        
                        # Apply roll_shift if present
                        if roll_shift != 0:
                            spectra = np.roll(spectra, shift=roll_shift, axis=0)
                        
                        # Sum across the specified channels for each pixel
                        if use_sdd_calib and energy_roi is not None:
                            import sdd_calibration_utils as sdd_calib
                            if sdd_calib_data is None:
                                sdd_calib_data = sdd_calib.load_calibration()
                            ch_start, ch_end = sdd_calib.get_calibrated_bounds(energy_roi[0], energy_roi[1], det_name, sdd_calib_data)
                            spectra_roi = np.sum(spectra[:, ch_start:ch_end], axis=1).astype(np.float32)
                        else:
                            ch_start, ch_end = channel_roi
                            spectra_roi = np.sum(spectra[:, ch_start:ch_end+1], axis=1).astype(np.float32)
                        
                        # Map to grid, ONLY for points within the final mask
                        grid_2d = np.zeros((ny, nx), dtype=np.float32)
                        
                        # Extract ix/iy/roi for the valid masked points within this file's limit
                        limit_mask = mask.copy()
                        limit_mask[limit:] = False
                        
                        # Points that are both in the file AND in the spatial mask
                        valid_map_indices = np.where(limit_mask)[0]
                        
                        if valid_map_indices.size > 0:
                            # Map 1D filtered data onto 2D grid
                            grid_2d[iy[valid_map_indices], ix[valid_map_indices]] = spectra_roi[valid_map_indices]
                        
                        # Normalize by I0 for this energy step
                        if i0_values is not None:
                            grid_2d = grid_2d / i0_values[en_idx]
                        
                        flipped_grid = np.flipud(grid_2d)
                        
                        # Store in individual detector stack
                        detector_stacks[det_name][:, :, en_idx] = flipped_grid
                        
                        # Add to overall total for this energy
                        total_sum_grid += flipped_grid
                            
                    except Exception as e:
                        print(f"    -> Error processing {det_name} at {energy} eV: {e}", file=sys.stderr)
                
                # Store the combined total in the sum stack
                sum_stack[:, :, en_idx] = total_sum_grid
                
                if (en_idx + 1) % 10 == 0 or en_idx == num_energies - 1:
                    print(f"    -> Progress: {en_idx + 1}/{num_energies} energies processed.")

            # Save Individual Detector Stacks
            for det_name, stack_data in detector_stacks.items():
                ds = measurement.create_dataset(det_name, data=stack_data, compression="gzip")
                ds.attrs['interpretation'] = 'spectrum'
                ds.attrs['long_name'] = f"{get_sdd_label(det_name, path_pack)} ROI Sum"
                ds.attrs['detector_position'] = str(get_sdd_label(det_name, path_pack))

            # Save the Overall Sum
            sum_ds = measurement.create_dataset('sum', data=sum_stack, compression="gzip")
            sum_ds.attrs['interpretation'] = 'spectrum'
            sum_ds.attrs['long_name'] = "Sum of All Detectors"

            # Calculate and Save the Average (All Detectors)
            avg_stack = sum_stack / max(1, len(detector_names))
            avg_ds = measurement.create_dataset('average', data=avg_stack, compression="gzip")
            avg_ds.attrs['interpretation'] = 'spectrum'
            avg_ds.attrs['long_name'] = "Average of All Detectors"

            # Calculate and Save Selected Average (Selected Detectors)
            selected_dets = path_pack.get('selected_detectors')
            if selected_dets and isinstance(selected_dets, (list, tuple, set)):
                selected_dets = [d for d in selected_dets if d in detector_stacks]
            else:
                selected_dets = list(detector_names)

            if not selected_dets:
                selected_dets = list(detector_names)

            selected_sum_stack = np.zeros((ny, nx, num_energies), dtype=np.float32)
            for det_name in selected_dets:
                selected_sum_stack += detector_stacks[det_name]
            
            selected_avg_stack = selected_sum_stack / len(selected_dets)
            sel_avg_ds = measurement.create_dataset('selected_average', data=selected_avg_stack, compression="gzip")
            sel_avg_ds.attrs['interpretation'] = 'spectrum'
            sel_avg_ds.attrs['long_name'] = f"Average of Selected Detectors ({','.join(selected_dets)})"
            
            measurement.attrs['selected_detectors'] = str(','.join(selected_dets))
            measurement.attrs['i0_source'] = str(i0_source)
            const_offset_h5 = path_pack.get('i0_const_offset', 0.0)
            const_op_h5 = path_pack.get('i0_const_op', 'Add')
            if normalize and const_offset_h5 != 0.0:
                measurement.attrs['i0_constant_offset'] = float(const_offset_h5)
                measurement.attrs['i0_constant_op'] = str(const_op_h5)
                if const_op_h5 == "Multiply":
                    measurement.attrs['i0_comment'] = f"I0 was modified by multiplying constant *{const_offset_h5:.4g}"
                elif const_op_h5 == "Divide":
                    measurement.attrs['i0_comment'] = f"I0 was modified by dividing constant /{const_offset_h5:.4g}"
                else:
                    measurement.attrs['i0_comment'] = f"I0 was modified by adding constant {const_offset_h5:+.4g}"

        print(f"\nSuccessfully saved PyMca-compatible HDF5 stack (multi-detector) to: {final_save_path}")
        print(f"Datasets: {', '.join(detector_names)}, sum, average, selected_average ({','.join(selected_dets)})")
        print(f"Default Signal: average")
        return final_save_path
        
    except Exception as e:
        print(f"Error creating HDF5 file: {e}", file=sys.stderr)

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Convert analyzed stack data to a PyMca-compatible HDF5 file.")
    parser.add_argument("h5_file_path", help="Path to the source HDF5 file from a stack scan.")
    parser.add_argument("output_h5_path", nargs='?', default=None, help="Optional: Path to the output HDF5 file. If omitted, a dialog will appear.")
    parser.add_argument("channel_roi_start", type=int, help="The start channel for the ROI sum.")
    parser.add_argument("channel_roi_end", type=int, help="The end channel for the ROI sum.")
    parser.add_argument("--map_roi", type=float, nargs=4, metavar=('X1', 'X2', 'Y1', 'Y2'),
                        help="Define a rectangular spatial ROI for spectrum calculations, e.g., --map_roi -1 1 -0.5 0.5")
    parser.add_argument("--raw", action="store_true", help="Export raw XANES without I0 division (default: I0-normalized).")

    args = parser.parse_args()
    
    print(f"Analyzing stack file: {args.h5_file_path}...")
    path_pack = analyze_sgm_bsky_data(args.h5_file_path)
    
    if path_pack:
        # For stack data, map_roi is not directly used for the 4D cube, but it's part of the context
        # We'll pass it along, though it's not directly used in the current implementation of save_pymca_stack_h5
        # If map_roi is not provided, we can default to the full scan range
        current_map_roi = args.map_roi
        if current_map_roi is None:
            x_coords = path_pack.get('x', np.array([]))
            y_coords = path_pack.get('y', np.array([]))
            if x_coords.size > 0 and y_coords.size > 0:
                current_map_roi = [np.min(x_coords), np.max(x_coords), np.min(y_coords), np.max(y_coords)]
            else:
                current_map_roi = [0, 0, 0, 0] # Default empty if no coords
            print(f"Using full scan range as map_roi: {current_map_roi}")

        save_pymca_stack_h5(path_pack, 
                            output_path=args.output_h5_path, 
                            channel_roi=(args.channel_roi_start, args.channel_roi_end),
                            map_roi=current_map_roi,
                            normalize=not args.raw)
    else:
        print("Failed to analyze stack. Aborting save to PyMca HDF5.", file=sys.stderr)