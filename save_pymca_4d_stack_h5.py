import numpy as np
import h5py
import sys
import os
from scipy.sparse import csr_matrix
import sdd_calibration_utils as sdd_calib
try:
    import tkinter as tk
    from tkinter import messagebox, filedialog
except (ImportError, ModuleNotFoundError):
    tk = None
    messagebox = None
    filedialog = None
from analyze_sgm_bsky_data import analyze_sgm_bsky_data, get_sdd_label
from alignment_utils import safe_filedialog_call, format_num_val, HAS_GUI
from save_pymca_stack_h5 import pymca_default_filename, validate_pymca_output_path


def _xrf_rebinning(detectors, calibration, n_channels):
    """Build count-conserving channel-overlap weights on a shared 10 eV grid."""
    parameters = {}
    for detector in detectors:
        try:
            gain = float(calibration[detector]['gain'])
            offset = float(calibration[detector]['offset'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid XRF calibration for {detector}") from exc
        if (not np.isfinite(gain) or gain <= 0 or not np.isfinite(offset)
                or (gain == 1.0 and offset == 0.0)):
            raise ValueError(f"Invalid XRF calibration for {detector}: gain={gain}, offset={offset}")
        parameters[detector] = (gain, offset)

    step = 10.0
    low = min(offset - gain / 2 for gain, offset in parameters.values())
    high = max(offset + gain * (n_channels - 0.5) for gain, offset in parameters.values())
    first = np.floor(low / step + 0.5) * step
    n_bins = int(np.ceil((high - (first - step / 2)) / step))
    edges = first - step / 2 + np.arange(n_bins + 1) * step
    matrices = {}
    for detector, (gain, offset) in parameters.items():
        source_edges = offset + (np.arange(n_channels + 1) - 0.5) * gain
        rows, columns, weights = [], [], []
        for channel in range(n_channels):
            start = max(0, np.searchsorted(edges, source_edges[channel], side='right') - 1)
            stop = min(n_bins, np.searchsorted(edges, source_edges[channel + 1], side='left'))
            for target in range(start, stop):
                overlap = min(edges[target + 1], source_edges[channel + 1]) - max(edges[target], source_edges[channel])
                if overlap > 0:
                    rows.append(target)
                    columns.append(channel)
                    weights.append(overlap / gain)
        matrices[detector] = csr_matrix((np.asarray(weights, dtype=np.float32), (rows, columns)),
                                        shape=(n_bins, n_channels))
    return first + np.arange(n_bins) * step, parameters, matrices


def _accumulate_xrf(dataset, data):
    for row in range(0, dataset.shape[0], 8):
        rows = slice(row, row + 8)
        dataset[rows] = dataset[rows] + data[rows]


def save_pymca_4d_stack_h5(path_pack, output_path=None, normalize=True, channel_roi=None, xrf_roi=None):
    """
    Converts an entire analyzed stack into a single 4D PyMca-compatible HDF5 file.
    
    Structure: (ny, nx, n_energies, n_channels).
    Calibrated XRF datasets use a shared energy grid; raw-channel datasets
    are retained in separate groups.
    
    The 3D preview dataset (sdd_xanes_stack_3d) defaults to the full XRF range (0-255)
    to allow for total intensity visualization or broad elemental analysis.
    
    Allows PyMca to:
    1. Scroll through energy points.
    2. Pick any pixel and see the full XRF spectrum.
    3. Perform PCA on XANES or XRF.
    4. Batch fit elemental distributions across the whole stack.
    """
    if not path_pack or not path_pack.get('sdd_files'):
        print("Error: Could not retrieve data paths or no SDD files found.", file=sys.stderr)
        return
    if path_pack.get('legacy_format'):
        print("Error: Calibrated 4D PyMca export is not yet supported for older SGM files.", file=sys.stderr)
        return

    # --- Determine the final save path ---
    final_save_path = output_path
    if not final_save_path:
        h5_src = path_pack.get('h5_file_path', '')
        initial_dir = path_pack.get('save_dir') if path_pack.get('save_dir') and path_pack.get('save_dir') != 'N/A' else (os.path.dirname(h5_src) if h5_src else os.getcwd())
        if initial_dir:
            os.makedirs(initial_dir, exist_ok=True)
        initial_name = (pymca_default_filename(h5_src, initial_dir, "_Elemental_PyMca.h5", "elemental")
                        if h5_src else "elemental_pymca.h5")
        
        func = getattr(filedialog, 'asksaveasfilename', 'asksaveasfilename') if filedialog else 'asksaveasfilename'
        final_save_path = safe_filedialog_call(
            func,
            title="Save 4D PyMca HDF5 Stack",
            initialdir=initial_dir,
            initialfile=initial_name,
            defaultextension=".h5",
            filetypes=[("HDF5 files", "*.h5"), ("All files", "*.*")]
        )
        if not final_save_path:
            from alignment_utils import get_safe_save_path
            final_save_path = get_safe_save_path(initial_dir, initial_name)
        elif not HAS_GUI and os.path.exists(final_save_path):
            from alignment_utils import get_safe_save_path
            safe_final = get_safe_save_path(os.path.dirname(final_save_path), os.path.basename(final_save_path))
            if safe_final != final_save_path:
                print(f"    -> [SAFE SAVE] File exists; auto-incremented to: {os.path.basename(safe_final)}")
                final_save_path = safe_final
        if not final_save_path:
            print("    -> Save operation cancelled.")
            return

    validate_pymca_output_path(final_save_path)

    # --- Extraction of Metadata ---
    x_raw = path_pack.get('x', np.array([]))
    y_raw = path_pack.get('y', np.array([]))
    if x_raw.size == 0 or y_raw.size == 0:
        print("Error: Coordinate data not found.", file=sys.stderr)
        return

    all_energies = np.array(sorted(path_pack['energies']))
    detector_names = sorted(path_pack['sdd_files'].keys())
    num_energies = len(all_energies)
    n_channels = 256
    
    # ROI and Alignment
    if xrf_roi is not None:
        path_pack['xrf_roi'] = xrf_roi
        path_pack['energy_roi'] = xrf_roi
        path_pack['use_sdd_calib'] = True

    if channel_roi is None:
        channel_roi = path_pack.get('channel_roi', (0, 255))
        print(f"    -> Inherited channel_roi from context: {channel_roi}")
    else:
        print(f"    -> Using provided channel_roi: {channel_roi}")
    
    use_sdd_calib = path_pack.get('use_sdd_calib', False)
    energy_roi = path_pack.get('energy_roi', xrf_roi)
    sdd_calib_data = path_pack.get('sdd_calib_data', None)
    if not sdd_calib_data:
        sdd_calib_data = sdd_calib.load_calibration()
    try:
        xrf_energy_ev, xrf_calibration, rebin_matrices = _xrf_rebinning(
            detector_names, sdd_calib_data, n_channels)
        for detector in detector_names:
            for energy in all_energies:
                source = path_pack['sdd_files'][detector].get(energy)
                if not source or not os.path.isfile(source):
                    raise ValueError(f"Missing SDD data for {detector} at excitation energy {energy} eV")
    except ValueError as exc:
        print(f"Error creating calibrated XRF export: {exc}", file=sys.stderr)
        return
    n_xrf_bins = len(xrf_energy_ev)
    if energy_roi is not None:
        use_sdd_calib = True
        print(f"    -> SDD Calibration is ACTIVE for 3D XANES preview. Energy ROI (xrf_roi): {energy_roi}")
        
    roll_shift = path_pack.get('roll_shift', 0)
    x_trim = path_pack.get('x_trim', 0.0)
    y_trim = path_pack.get('y_trim', 0.0)
    
    # Grid Determination
    min_x, max_x = np.min(x_raw), np.max(x_raw)
    min_y, max_y = np.min(y_raw), np.max(y_raw)
    
    # Simple grid inference
    dx = np.abs(np.diff(x_raw))
    valid_dx = dx[dx > 1e-5]
    step_x = np.median(valid_dx) if valid_dx.size > 0 else 1.0
    
    dy = np.abs(np.diff(y_raw))
    valid_dy = dy[dy > 1e-5]
    step_y = np.median(valid_dy) if valid_dy.size > 0 else 1.0
    
    nx = int(np.round((max_x - min_x) / step_x)) + 1
    ny = int(np.round((max_y - min_y) / step_y)) + 1
    
    print(f"Detected Grid: {ny} x {nx}")
    print(f"Energies: {num_energies}")
    
    # Index mapping
    ix = np.round((x_raw - min_x) / step_x).astype(int)
    iy = np.round((y_raw - min_y) / step_y).astype(int)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    # --- Handle Normalization (I0) ---
    i0_values = np.ones(num_energies)
    i0_source = "None"
    
    if normalize:
        if 'ext_i0_values' in path_pack and path_pack['ext_i0_values'] is not None:
            i0_values = path_pack['ext_i0_values']
            i0_source = path_pack.get('i0_source', 'External')
        else:
            # Try internal mcc1
            mcc1_means = []
            mcc_data_dict = path_pack.get('mcc_data', {})
            mcc_channels = path_pack.get('mcc_channel_names', [])
            mcc1_idx = -1
            for idx, name in enumerate(mcc_channels):
                if any(k in name.lower().strip() for k in ['ch1', 'mcc1', '1']):
                    mcc1_idx = idx
                    break
            
            if mcc1_idx != -1 and mcc_data_dict:
                for energy in all_energies:
                    energy_mcc = mcc_data_dict.get(energy)
                    if energy_mcc is not None and energy_mcc.shape[0] > 0:
                        val = energy_mcc[:, mcc1_idx].mean()
                        mcc1_means.append(val if not np.isnan(val) else 1.0)
                    else:
                        mcc1_means.append(1.0)
                if np.any(np.array(mcc1_means) != 1.0):
                    i0_values = np.array(mcc1_means)
                    i0_source = "mcc1"
        
        # Ensure I0 is positive and avoid division by zero or negative values
        i0_values = np.abs(i0_values)
        i0_values = np.where(i0_values <= 0, 1.0, i0_values)
        
        # Apply manual energy calibration if enabled (External I0 Only)
        if path_pack.get('i0_calib_enabled') and "Internal" not in i0_source and "mcc" not in i0_source.lower():
            shift = path_pack.get('i0_energy_shift', 0.0)
            if shift != 0:
                # We apply the shift to the 'all_energies' used for interpolation and for the axis
                # Since the stack was already interpolated, we just need to ensure the energy AXIS matches
                # But wait, in 4D stack, the interpolation happens during loading.
                # Actually, the simplest way is to shift the energy axis saved in HDF5.
                i0_source += f" (Energy Shifted by {shift:+.2f} eV)"
            
        print(f"Normalizing by {i0_source}...")

    # --- Process and Save to HDF5 ---
    try:
        os.makedirs(os.path.dirname(os.path.abspath(final_save_path)), exist_ok=True)
        with h5py.File(final_save_path, 'w') as f:
            f.attrs['NX_class'] = 'NXroot'
            f.attrs['default'] = 'entry'
            f.attrs['creator'] = 'save_pymca_4d_stack_h5.py'
            
            entry = f.create_group('entry')
            entry.attrs['NX_class'] = 'NXentry'
            entry.attrs['default'] = 'xrf_measurement'
            
            x_axis = np.linspace(min_x, max_x, nx).astype(np.float32)
            y_axis = np.linspace(max_y, min_y, ny).astype(np.float32)
            chan_axis = np.arange(n_channels).astype(np.float32)
            # Final Energy Axis
            final_energies = all_energies.astype(np.float32)
            if path_pack.get('i0_calib_enabled') and "Internal" not in i0_source and "mcc" not in i0_source.lower():
                final_energies += path_pack.get('i0_energy_shift', 0.0)
            
            f.create_dataset('energy', data=final_energies)

            # --- 1. XRF 3D Measurement (Y, X, Channels) ---
            xrf_meas = entry.create_group('xrf_measurement')
            xrf_meas.attrs['NX_class'] = 'NXdata'
            xrf_meas.attrs['axes'] = ['y', 'x', 'channels']
            xrf_meas.attrs['signal'] = 'sdd_xrf_stack_3d'
            xrf_meas.attrs['y_indices'] = np.array([0], dtype=np.int32)
            xrf_meas.attrs['x_indices'] = np.array([1], dtype=np.int32)
            xrf_meas.attrs['channels_indices'] = np.array([2], dtype=np.int32)
            xrf_meas.attrs['i0_source'] = i0_source
            xrf_meas.attrs['nx'] = int(nx)
            xrf_meas.attrs['ny'] = int(ny)
            xrf_meas.attrs['rows'] = int(ny)
            xrf_meas.attrs['cols'] = int(nx)
            xrf_meas.create_dataset('y', data=y_axis)
            xrf_meas.create_dataset('x', data=x_axis)
            xrf_meas.create_dataset('channels', data=np.arange(n_xrf_bins, dtype=np.float32))
            xrf_meas.create_dataset('xrf_energy', data=xrf_energy_ev / 1000).attrs['units'] = 'keV'
            xrf_meas.create_dataset('calibration', data=[xrf_energy_ev[0] / 1000, 0.01, 0.0]).attrs['units'] = 'keV'

            raw_xrf_meas = entry.create_group('raw_xrf_measurement')
            raw_xrf_meas.attrs['NX_class'] = 'NXdata'
            raw_xrf_meas.attrs['axes'] = ['y', 'x', 'channels']
            raw_xrf_meas.attrs['signal'] = 'sdd_xrf_stack_3d'
            raw_xrf_meas.attrs['y_indices'] = np.array([0], dtype=np.int32)
            raw_xrf_meas.attrs['x_indices'] = np.array([1], dtype=np.int32)
            raw_xrf_meas.attrs['channels_indices'] = np.array([2], dtype=np.int32)
            raw_xrf_meas.create_dataset('y', data=y_axis)
            raw_xrf_meas.create_dataset('x', data=x_axis)
            raw_xrf_meas.create_dataset('channels', data=chan_axis)

            # --- 2. XANES 3D Measurement (Y, X, Energy) ---
            xanes_meas = entry.create_group('xanes_measurement')
            xanes_meas.attrs['NX_class'] = 'NXdata'
            xanes_meas.attrs['ipfy_mode'] = path_pack.get('ipfy_mode', False)
            xanes_meas.attrs['axes'] = ['y', 'x', 'energy']
            xanes_meas.attrs['signal'] = 'sdd_xanes_stack_3d'
            xanes_meas.attrs['y_indices'] = np.array([0], dtype=np.int32)
            xanes_meas.attrs['x_indices'] = np.array([1], dtype=np.int32)
            xanes_meas.attrs['energy_indices'] = np.array([2], dtype=np.int32)
            xanes_meas.attrs['i0_source'] = i0_source
            xanes_meas.attrs['nx'] = int(nx)
            xanes_meas.attrs['ny'] = int(ny)
            xanes_meas.attrs['rows'] = int(ny)
            xanes_meas.attrs['cols'] = int(nx)
            xanes_meas.create_dataset('y', data=y_axis)
            xanes_meas.create_dataset('x', data=x_axis)
            xanes_meas.create_dataset('energy', data=final_energies)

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
            meta_group.attrs['rows'] = int(ny)
            meta_group.attrs['cols'] = int(nx)
            meta_group.attrs['normalized'] = "Yes" if normalize else "No"
            meta_group.attrs['roll_shift'] = roll_shift
            meta_group.attrs['x_trim'] = x_trim
            meta_group.attrs['y_trim'] = y_trim

            # SDD Calibration metadata
            meta_group.attrs['sdd_calibration_enabled'] = "Yes" if use_sdd_calib else "No"
            meta_group.attrs['xrf_spectra_calibrated'] = "Yes"
            if sdd_calib_data:
                meta_calib = sdd_calib_data.get('_metadata', {})
                meta_group.attrs['sdd_calibration_file'] = "sdd_calibration.json"
                meta_group.attrs['sdd_calibration_scan_used'] = str(meta_calib.get('scan_used', 'N/A'))
                edges = meta_calib.get('edges_used', 'N/A')
                if isinstance(edges, list):
                    edges = ", ".join(edges)
                meta_group.attrs['sdd_calibration_edges_used'] = str(edges)
                if 'last_updated' in meta_calib:
                    meta_group.attrs['sdd_calibration_date'] = str(meta_calib['last_updated'])
            calibration_group = meta_group.create_group('sdd_xrf_calibration')
            for detector, (gain, offset) in xrf_calibration.items():
                detector_group = calibration_group.create_group(detector)
                detector_group.attrs['gain_ev_per_channel'] = gain
                detector_group.attrs['offset_ev'] = offset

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

            # --- 3. Full 4D Measurement (Y, X, Energy, Channels) ---
            full_meas = entry.create_group('full_4d_measurement')
            full_meas.attrs['NX_class'] = 'NXdata'
            full_meas.attrs['axes'] = ['y', 'x', 'energy', 'channels']
            full_meas.attrs['y_indices'] = np.array([0], dtype=np.int32)
            full_meas.attrs['x_indices'] = np.array([1], dtype=np.int32)
            full_meas.attrs['energy_indices'] = np.array([2], dtype=np.int32)
            full_meas.attrs['channels_indices'] = np.array([3], dtype=np.int32)
            full_meas.attrs['i0_source'] = i0_source
            const_offset_4d = path_pack.get('i0_const_offset', 0.0)
            const_op_4d = path_pack.get('i0_const_op', 'Add')
            if const_offset_4d != 0.0:
                full_meas.attrs['i0_constant_offset'] = float(const_offset_4d)
                full_meas.attrs['i0_constant_op'] = str(const_op_4d)
                if const_op_4d == "Multiply":
                    full_meas.attrs['i0_comment'] = f"I0 was modified by multiplying constant *{const_offset_4d:.4g}"
                elif const_op_4d == "Divide":
                    full_meas.attrs['i0_comment'] = f"I0 was modified by dividing constant /{const_offset_4d:.4g}"
                else:
                    full_meas.attrs['i0_comment'] = f"I0 was modified by adding constant {const_offset_4d:+.4g}"
            full_meas.attrs['nx'] = int(nx)
            full_meas.attrs['ny'] = int(ny)
            full_meas.attrs['rows'] = int(ny)
            full_meas.attrs['cols'] = int(nx)
            full_meas.create_dataset('y', data=y_axis)
            full_meas.create_dataset('x', data=x_axis)
            full_meas.create_dataset('energy', data=final_energies)
            full_meas.create_dataset('channels', data=np.arange(n_xrf_bins, dtype=np.float32))
            full_meas.create_dataset('xrf_energy', data=xrf_energy_ev / 1000).attrs['units'] = 'keV'
            full_meas.create_dataset('calibration', data=[xrf_energy_ev[0] / 1000, 0.01, 0.0]).attrs['units'] = 'keV'

            raw_full_meas = entry.create_group('raw_full_4d_measurement')
            raw_full_meas.attrs['NX_class'] = 'NXdata'
            raw_full_meas.attrs['axes'] = ['y', 'x', 'energy', 'channels']
            raw_full_meas.attrs['signal'] = 'sdd_sum_4d'
            raw_full_meas.attrs['y_indices'] = np.array([0], dtype=np.int32)
            raw_full_meas.attrs['x_indices'] = np.array([1], dtype=np.int32)
            raw_full_meas.attrs['energy_indices'] = np.array([2], dtype=np.int32)
            raw_full_meas.attrs['channels_indices'] = np.array([3], dtype=np.int32)
            raw_full_meas.create_dataset('y', data=y_axis)
            raw_full_meas.create_dataset('x', data=x_axis)
            raw_full_meas.create_dataset('energy', data=final_energies)
            raw_full_meas.create_dataset('channels', data=chan_axis)

            # Create Datasets
            # XRF 3D
            xrf_dataset_3d = xrf_meas.create_dataset('sdd_xrf_stack_3d', (ny, nx, n_xrf_bins),
                                                     dtype=np.float32, compression="gzip")
            xrf_dataset_3d.attrs['interpretation'] = 'spectrum'
            xrf_dataset_3d.attrs['long_name'] = "XRF Stack (Energy Sum)"

            xrf_det_datasets_3d = {}
            raw_xrf_det_datasets_3d = {}
            raw_xrf_dataset_3d = raw_xrf_meas.create_dataset(
                'sdd_xrf_stack_3d', (ny, nx, n_channels), dtype=np.float32, compression="gzip")
            raw_xrf_dataset_3d.attrs['interpretation'] = 'spectrum'
            for det in detector_names:
                ds = xrf_meas.create_dataset(det, (ny, nx, n_xrf_bins), dtype=np.float32, compression="gzip")
                ds.attrs['interpretation'] = 'spectrum'
                det_lbl = get_sdd_label(det, path_pack)
                ds.attrs['long_name'] = f"{det_lbl} XRF Stack (Energy Sum)"
                ds.attrs['detector_position'] = str(det_lbl)
                xrf_det_datasets_3d[det] = ds
                raw_ds = raw_xrf_meas.create_dataset(det, (ny, nx, n_channels), dtype=np.float32, compression="gzip")
                raw_ds.attrs['interpretation'] = 'spectrum'
                raw_xrf_det_datasets_3d[det] = raw_ds

            # XANES 3D
            roi_ch = path_pack.get('channel_roi', (0, 255))
            sum_dataset_3d = xanes_meas.create_dataset('sdd_xanes_stack_3d', (ny, nx, num_energies), 
                                                       dtype=np.float32, compression="gzip")
            sum_dataset_3d.attrs['interpretation'] = 'spectrum' 
            sum_dataset_3d.attrs['long_name'] = f"XANES Stack (Ch {roi_ch[0]}-{roi_ch[1]})"

            xanes_det_datasets_3d = {}
            for det in detector_names:
                ds = xanes_meas.create_dataset(det, (ny, nx, num_energies), dtype=np.float32, compression="gzip")
                ds.attrs['interpretation'] = 'spectrum'
                det_lbl = get_sdd_label(det, path_pack)
                ds.attrs['long_name'] = f"{det_lbl} XANES Stack (Ch {roi_ch[0]}-{roi_ch[1]})"
                ds.attrs['detector_position'] = str(det_lbl)
                xanes_det_datasets_3d[det] = ds

            # FULL 4D
            sum_dataset_4d = full_meas.create_dataset('sdd_sum_4d', (ny, nx, num_energies, n_xrf_bins),
                                                      dtype=np.float32, compression="gzip")
            sum_dataset_4d.attrs['interpretation'] = 'spectrum'
            full_meas.attrs['signal'] = 'sdd_sum_4d'
            raw_sum_dataset_4d = raw_full_meas.create_dataset(
                'sdd_sum_4d', (ny, nx, num_energies, n_channels), dtype=np.float32, compression="gzip")
            raw_sum_dataset_4d.attrs['interpretation'] = 'spectrum'

            det_datasets_4d = {}
            raw_det_datasets_4d = {}
            for det in detector_names:
                ds = full_meas.create_dataset(det, (ny, nx, num_energies, n_xrf_bins),
                                              dtype=np.float32, compression="gzip")
                ds.attrs['interpretation'] = 'spectrum'
                det_datasets_4d[det] = ds
                raw_ds = raw_full_meas.create_dataset(det, (ny, nx, num_energies, n_channels),
                                                     dtype=np.float32, compression="gzip")
                raw_ds.attrs['interpretation'] = 'spectrum'
                raw_det_datasets_4d[det] = raw_ds

            # Loop through energies to populate
            print(f"Building stacks (XRF 3D, XANES 3D, Full 4D Hypercube)...")
            
            for en_idx, energy in enumerate(all_energies):
                norm_factor = i0_values[en_idx]
                energy_sum_4d = np.zeros((ny, nx, n_xrf_bins), dtype=np.float32)
                raw_energy_sum_4d = np.zeros((ny, nx, n_channels), dtype=np.float32)
                xanes_preview_grid = np.zeros((ny, nx), dtype=np.float32)
                
                for det in detector_names:
                    sdd_path = path_pack['sdd_files'][det].get(energy)
                    if sdd_path:
                        data_1d = np.fromfile(sdd_path, dtype=np.uint32)
                        limit = min(len(data_1d) // n_channels, len(ix))
                        if limit == 0:
                            raise ValueError(f"No complete spectra for {det} at {energy} eV")
                        
                        spectra = data_1d[:limit*n_channels].reshape((limit, n_channels)).astype(np.float32)
                        
                        if roll_shift != 0:
                            spectra = np.roll(spectra, shift=roll_shift, axis=0)
                        
                        # Map to grid
                        grid_3d = np.zeros((ny, nx, n_channels), dtype=np.float32)
                        grid_3d[iy[:limit], ix[:limit], :] = spectra
                        grid_3d = np.flipud(grid_3d) # Match coordinate convention
                        
                        if normalize:
                            grid_3d /= norm_factor
                        
                        raw_det_datasets_4d[det][:, :, en_idx, :] = grid_3d
                        raw_energy_sum_4d += grid_3d
                        calibrated = (rebin_matrices[det] @ grid_3d.reshape(-1, n_channels).T).T
                        calibrated = calibrated.reshape(ny, nx, n_xrf_bins)
                        det_datasets_4d[det][:, :, en_idx, :] = calibrated
                        energy_sum_4d += calibrated
                            
                        # Calculate XANES 3D preview grid contribution for this detector
                        if use_sdd_calib and energy_roi is not None:
                            ch_start_det, ch_end_det = sdd_calib.get_calibrated_bounds(energy_roi[0], energy_roi[1], det, sdd_calib_data)
                            xanes_det_sum = np.sum(grid_3d[:, :, ch_start_det:ch_end_det], axis=2)
                        else:
                            ch_start_det, ch_end_det = channel_roi
                            xanes_det_sum = np.sum(grid_3d[:, :, ch_start_det:ch_end_det+1], axis=2)
                        
                        xanes_preview_grid += xanes_det_sum
                        
                        # Save detector-specific XANES slice directly
                        xanes_det_datasets_3d[det][:, :, en_idx] = xanes_det_sum
                        
                        # Accumulate detector-specific XRF
                        _accumulate_xrf(xrf_det_datasets_3d[det], calibrated)
                        _accumulate_xrf(raw_xrf_det_datasets_3d[det], grid_3d)

                sum_dataset_4d[:, :, en_idx, :] = energy_sum_4d
                raw_sum_dataset_4d[:, :, en_idx, :] = raw_energy_sum_4d
                _accumulate_xrf(xrf_dataset_3d, energy_sum_4d)
                _accumulate_xrf(raw_xrf_dataset_3d, raw_energy_sum_4d)

                sum_dataset_3d[:, :, en_idx] = xanes_preview_grid
                if (en_idx + 1) % 20 == 0 or en_idx == num_energies - 1:
                    print(f"    -> Progress: {en_idx + 1}/{num_energies} energies.")

        print(f"\n[SUCCESS] Multi-mode HDF5 saved to: {final_save_path}")
        print(f"XRF calibration for PyMCA fitting: zero={xrf_energy_ev[0] / 1000:g} keV, gain=0.01 keV/channel")
        print("1. For XRF ROI Imaging: Open 'xrf_measurement/sdd_xrf_stack_3d'")
        print("2. For XANES PCA: Open 'xanes_measurement/sdd_xanes_stack_3d' -> 'Load as 1D Stack'")
        print("3. For Full Hypercube: Open 'full_4d_measurement'")
        return final_save_path

    except Exception as e:
        print(f"Error creating 4D HDF5: {e}", file=sys.stderr)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python save_pymca_4d_stack_h5.py [h5_stack_file]")
    else:
        src_h5 = sys.argv[1]
        print(f"Analyzing stack: {src_h5}")
        pp = analyze_sgm_bsky_data(src_h5)
        if pp:
            save_pymca_4d_stack_h5(pp)
