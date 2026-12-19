import numpy as np
from legacy_sgm_sources import read_sdd_source, sdd_source_exists
import matplotlib.pyplot as plt
import os
import sys
from scipy.signal import find_peaks
import ipywidgets as widgets
from IPython.display import display, clear_output

# Import project utilities
from analyze_sgm_bsky_data import analyze_sgm_bsky_data, browse_beamline_data
from alignment_utils import HAS_GUI
import sdd_calibration_utils as calib_utils
from sdd_element_roi_utils import ELEMENT_EMISSION_LINES


def _on_calibration_figure_click(event):
    if event.dblclick and event.button == 1:
        from plot_sgm_bsky_data import _copy_fig_to_clipboard
        _copy_fig_to_clipboard(event.canvas.figure)


class SDDCalibrationGUI:
    def __init__(self, data_pack=None):
        self.data_pack = data_pack
        self.current_spectra = {} # {sdd_id: array_of_256}
        self.calibrations = calib_utils.load_calibration()
        self.detected_peaks_all = {} # {sdd_id: array_of_peak_channels}
        self.detector_active = {} # {sdd_id: Checkbox}
        
        peak_names = (
            "B-K", "C-K", "N-K", "O-K", "F-K", "Na-K", "Mg-K", "Al-K", "Si-K",
            "K-L", "Ca-L", "Sc-L", "Ti-L", "V-L", "Cr-L", "Mn-L", "Fe-L",
            "Co-L", "Ni-L", "Cu-L", "Zn-L", "Ga-L", "Ge-L", "As-L", "Se-L", "Br-L",
            "Mo-M", "Ru-M", "Ba-M", "La-M", "Ce-M", "Pr-M", "Nd-M", "Sm-M", "Eu-M",
            "Gd-M", "Tb-M", "Dy-M", "Ho-M", "Er-M", "Tm-M", "Yb-M", "Lu-M",
        )
        self.standard_peaks = {
            name: ELEMENT_EMISSION_LINES[tuple(name.upper().split("-"))]
            for name in peak_names
        }
        
        self.detector_widgets = {} # {sdd_id: [widgets for each point]}
        self.setup_ui()

    def setup_ui(self):
        self.out = widgets.Output()
        self.out_plot = widgets.Output()
        self.browser_box = widgets.VBox([])
        
        # 1. File Loading Row
        self.btn_load = widgets.Button(description="Load Standard Scan", button_style='info')
        self.btn_load.on_click(self.on_load_clicked)
        self.browser_mode = widgets.Dropdown(
            options=[("Auto", "auto"), ("Desktop", "desktop"), ("Inline", "inline")],
            value="auto", description="Browser:",
            tooltip="Auto uses a desktop dialog when available, otherwise an inline browser on the kernel computer.",
            layout=widgets.Layout(width='220px'),
        )
        self.browser_mode.observe(self.on_browser_mode_changed, names='value')
        self.txt_file = widgets.Label(value="No file loaded.")
        
        # 2. Global Detection Settings
        # Increased sensitivity range (min 0.001)
        self.threshold = widgets.FloatSlider(value=0.05, min=0.001, max=0.9, step=0.001, 
                                             description="Threshold:", continuous_update=False, readout_format='.3f')
        self.distance = widgets.IntSlider(value=10, min=2, max=100, step=1, description="Distance:", continuous_update=False)
        self.log_scale = widgets.Checkbox(value=False, description="Log Scale", indent=False, layout=widgets.Layout(width='110px'))
        self.num_points = widgets.Dropdown(options=[2, 3, 4], value=2, description="Points:", style={'description_width': '55px'}, layout=widgets.Layout(width='150px'))
        
        self.threshold.observe(self.update_ui_on_params, names='value')
        self.distance.observe(self.update_ui_on_params, names='value')
        self.log_scale.observe(self.update_ui_on_params, names='value')
        self.num_points.observe(self.update_point_count, names='value')

        settings_box = widgets.HBox([self.threshold, self.distance, self.log_scale, self.num_points])
        
        # 3. Target Energy Points
        self.point_configs = []
        for i in range(4):
            p_name = widgets.Dropdown(options=list(self.standard_peaks.keys()) + ["Custom"], 
                                      value=list(self.standard_peaks.keys())[i] if i < len(self.standard_peaks) else "Custom",
                                      description=f"Point {i+1}:", style={'description_width': '65px'}, layout=widgets.Layout(width='220px'))
            p_val = widgets.FloatText(value=self.standard_peaks.get(p_name.value, 0.0), description="eV:", style={'description_width': '35px'}, layout=widgets.Layout(width='170px'))
            
            def make_updater(name_w, val_w):
                def update_val(change):
                    if change['new'] != "Custom":
                        val_w.value = self.standard_peaks.get(change['new'], 0.0)
                return update_val
            
            p_name.observe(make_updater(p_name, p_val), names='value')
            
            row = widgets.HBox([p_name, p_val])
            if i >= 2: row.layout.display = 'none' # Start with 2 points
            self.point_configs.append({'name': p_name, 'val': p_val, 'row': row})
            
        points_box = widgets.VBox([p['row'] for p in self.point_configs])
        
        # 4. Detector Assignments Area
        self.detector_box = widgets.VBox([])
        
        # 5. Actions
        self.btn_calc = widgets.Button(description="Calculate & Save Calibration", button_style='success', disabled=True, layout=widgets.Layout(width='260px'))
        self.btn_calc.on_click(self.on_save_clicked)
        
        self.btn_export = widgets.Button(description="Export XRF Spectra (CSV)", button_style='warning', disabled=True, layout=widgets.Layout(width='220px'))
        self.btn_export.on_click(self.on_export_clicked)
        
        actions_box = widgets.HBox([self.btn_calc, self.btn_export])
        
        self.status = widgets.HTML(value="<b>Status:</b> Please load a standard scan (e.g. AlPO4, Cryolite, MgO)")
        
        # Main Layout
        self.ui = widgets.VBox([
            widgets.HTML("<h2>XRF SDD Energy Calibration Tool</h2>"),
            widgets.HBox([self.btn_load, self.browser_mode, self.txt_file],
                         layout=widgets.Layout(flex_flow='row wrap')),
            self.browser_box,
            widgets.HTML("<hr><b>1. Detection Settings</b>"),
            settings_box,
            widgets.HTML("<hr><b>2. Target Energies (eV)</b>"),
            points_box,
            widgets.HTML("<hr><b>3. Per-Detector Peak Selection</b>"),
            self.detector_box,
            widgets.HTML("<hr>"),
            actions_box,
            self.status,
            widgets.HTML("Double-click the figure to copy it to the Windows clipboard."),
            self.out_plot,
            self.out
        ])

    def update_point_count(self, change):
        n = change['new']
        for i, config in enumerate(self.point_configs):
            config['row'].layout.display = 'flex' if i < n else 'none'
        self.rebuild_detector_widgets()

    def update_ui_on_params(self, change):
        if self.data_pack:
            self.plot_spectra()
            self.rebuild_detector_widgets()

    def on_browser_mode_changed(self, change):
        self.browser_box.children = []

    def on_browse_clicked(self, b):
        """Toggle the inline browser for files accessible to the notebook kernel."""
        if len(self.browser_box.children) > 0:
            self.browser_box.children = []
            return

        def on_scan_loaded(loaded_item):
            if loaded_item:
                if isinstance(loaded_item, str):
                    self.status.value = f"<b>Loading:</b> {os.path.basename(loaded_item)} ..."
                    with self.out:
                        loaded_data = analyze_sgm_bsky_data(loaded_item)
                else:
                    loaded_data = loaded_item
                if not loaded_data:
                    self.status.value = "<b>Status:</b> Loading failed. See the output below and select another scan."
                    return
                self.data_pack = loaded_data
                self.browser_box.children = []
                self._apply_loaded_data_pack()

        # Build inline browser
        browser_ui = browse_beamline_data(
            on_load=on_scan_loaded, auto_display=False, title="Select Standard Scan",
        )
        if browser_ui is not None:
            self.browser_box.children = [
                browser_ui,
            ]
            self.status.value = "<b>Status:</b> Select a standard scan in the inline browser."
        else:
            self.status.value = "<b>Status:</b> Inline browser unavailable. See the notebook output."

    def _apply_loaded_data_pack(self):
        if not self.data_pack:
            return
        h5_path = self.data_pack['h5_file_path']
        norm = os.path.normpath(h5_path)
        parts = norm.split(os.sep)
        display_name = os.path.join(parts[-2], parts[-1]) if len(parts) >= 2 else os.path.basename(h5_path)
        self.txt_file.value = display_name
        self.process_data()
        self.plot_spectra()
        self.rebuild_detector_widgets()
        self.btn_calc.disabled = False
        self.btn_export.disabled = False
        self.status.value = "<b>Status:</b> Data loaded. Assign peaks for each detector."

    def on_load_clicked(self, b):
        use_desktop = self.browser_mode.value == 'desktop' or (
            self.browser_mode.value == 'auto' and HAS_GUI
        )
        if not use_desktop:
            self.on_browse_clicked(b)
            return
        if not HAS_GUI:
            self.status.value = "<b>Status:</b> Desktop browsing is unavailable. Choose Inline or enable desktop/Tkinter access."
            return
        self.browser_box.children = []
        with self.out:
            clear_output()
            print("Opening file browser...")
            loaded_data = analyze_sgm_bsky_data()
            if not loaded_data:
                self.status.value = "<b>Status:</b> No scan loaded (cancelled or loading failed). See the output above."
                return
            self.data_pack = loaded_data
            self._apply_loaded_data_pack()

    def process_data(self):
        """Sums spectra for each detector across a subset of energies for speed."""
        self.current_spectra = {}
        all_energies = self.data_pack['energies']
        
        # Sample up to 20 energies to get a good representative spectrum
        step = max(1, len(all_energies) // 20)
        energies_to_sum = all_energies[::step]
        
        for sdd_id in sorted(self.data_pack['sdd_files'].keys()):
            sum_spec = np.zeros(256)
            for energy in energies_to_sum:
                p = self.data_pack['sdd_files'][sdd_id].get(energy)
                if p and sdd_source_exists(p):
                    try:
                        d1d = read_sdd_source(p).reshape(-1)
                        num_pixels = len(d1d) // 256
                        if num_pixels > 0:
                            spec_2d = d1d[:num_pixels*256].reshape((num_pixels, 256))
                            sum_spec += np.sum(spec_2d, axis=0)
                    except: pass
            self.current_spectra[sdd_id] = sum_spec

    def plot_spectra(self):
        with self.out_plot:
            clear_output(wait=True)
            num_dets = len(self.current_spectra)
            if num_dets == 0: return
            
            fig, axes = plt.subplots(num_dets, 1, figsize=(10, 3 * num_dets), sharex=True)
            fig.canvas.mpl_connect('button_press_event', _on_calibration_figure_click)
            if num_dets == 1: axes = [axes]
            
            self.detected_peaks_all = {}
            
            for i, (sdd_id, spec) in enumerate(self.current_spectra.items()):
                ax = axes[i]
                channels = np.arange(256)
                ax.plot(channels, spec, label=f"{sdd_id} Raw", color='blue', alpha=0.6)
                if self.log_scale.value: ax.set_yscale('log')
                
                # Peak detection
                h = np.max(spec) * self.threshold.value
                d = self.distance.value
                peaks, _ = find_peaks(spec, height=h, distance=d)
                self.detected_peaks_all[sdd_id] = peaks
                
                for idx, p in enumerate(peaks):
                    ax.axvline(p, color='gray', linestyle=':', alpha=0.3)
                    ax.text(p, np.max(spec)*0.8 if not self.log_scale.value else np.max(spec), 
                            f"ID:{idx}\nCh:{p}", color='black', fontsize=8, ha='center')
                
                ax.set_ylabel("Counts")
                ax.set_title(f"Detector: {sdd_id}")
                ax.legend()
            
            axes[-1].set_xlabel("Channel")
            plt.tight_layout()
            plt.show()

    def rebuild_detector_widgets(self):
        rows = []
        n_pts = self.num_points.value
        
        for sdd_id in sorted(self.current_spectra.keys()):
            # Detect if truly zero signal (dead detector)
            spec = self.current_spectra.get(sdd_id, np.zeros(256))
            peaks = self.detected_peaks_all.get(sdd_id, [])
            is_zero_signal = np.all(spec == 0) or np.max(spec) == 0
            
            # Create active checkbox if not present (default to False ONLY if zero signal)
            if sdd_id not in self.detector_active:
                self.detector_active[sdd_id] = widgets.Checkbox(
                    value=not is_zero_signal, 
                    description="Active",
                    indent=False,
                    layout=widgets.Layout(width='90px', min_width='85px')
                )
            
            active_checkbox = self.detector_active[sdd_id]
            
            peak_options = [("Manual", -1)] + [(f"Peak {i} (Ch {p})", i) for i, p in enumerate(peaks)]
            
            det_label = widgets.HTML(
                value=f"<b>{sdd_id} Assignments:</b>",
                layout=widgets.Layout(width='150px', min_width='145px')
            )
            
            point_selectors = []
            for i in range(n_pts):
                sel = widgets.Dropdown(
                    options=peak_options,
                    value=i if i < len(peaks) else -1,
                    description=f"P{i+1}:",
                    style={'description_width': '35px'},
                    layout=widgets.Layout(width='270px', min_width='240px')
                )
                # Default distinct manual channel values (e.g. 50, 100, 150) to prevent duplicate [0,0,0] errors
                default_man_ch = peaks[i] if i < len(peaks) else (i + 1) * 50
                man = widgets.IntText(
                    value=default_man_ch, 
                    description="Manual Ch:", 
                    style={'description_width': '75px'}, 
                    layout=widgets.Layout(width='190px', min_width='180px')
                )
                
                # Hide manual if peak ID selected
                def make_man_toggle(s, m):
                    def toggle(change): m.layout.display = 'flex' if change['new'] == -1 else 'none'
                    return toggle
                sel.observe(make_man_toggle(sel, man), names='value')
                man.layout.display = 'none' if sel.value != -1 else 'flex'
                
                point_selectors.append({
                    'sel': sel,
                    'man': man,
                    'box': widgets.HBox([sel, man], layout=widgets.Layout(margin='0 10px 0 0'))
                })
            
            # Setup active state change observer to disable/enable dropdowns
            def make_active_observer(selectors_list):
                def observer(change):
                    disabled = not change['new']
                    for ps in selectors_list:
                        ps['sel'].disabled = disabled
                        ps['man'].disabled = disabled
                return observer
            active_checkbox.observe(make_active_observer(point_selectors), names='value')
            
            # Initial state setup
            disabled = not active_checkbox.value
            for ps in point_selectors:
                ps['sel'].disabled = disabled
                ps['man'].disabled = disabled
            
            self.detector_widgets[sdd_id] = point_selectors
            rows.append(widgets.HBox([det_label, active_checkbox] + [ps['box'] for ps in point_selectors]))
        
        self.detector_box.children = rows

    def on_save_clicked(self, b):
        new_calib = {}
        n_pts = self.num_points.value
        target_energies = [p['val'].value for p in self.point_configs[:n_pts]]
        
        summary_text = "<b>Calibration Summary:</b><br>"
        
        for sdd_id, selectors in self.detector_widgets.items():
            # Check if active checkbox is checked
            is_active = self.detector_active[sdd_id].value if sdd_id in self.detector_active else True
            
            if not is_active:
                gain, offset = 1.0, 0.0
                new_calib[sdd_id] = {"gain": round(gain, 4), "offset": round(offset, 4)}
                summary_text += f" - {sdd_id}: Inactive (Default Gain=1.0, Offset=0.0)<br>"
                continue
                
            channels = []
            for i in range(n_pts):
                sel_idx = selectors[i]['sel'].value
                if sel_idx == -1:
                    channels.append(selectors[i]['man'].value)
                else:
                    channels.append(self.detected_peaks_all[sdd_id][sel_idx])
            
            # Check for duplicate channel selection
            if len(set(channels)) < len(channels):
                self.status.value = f"<b>Status:</b> <font color='red'>Error: Duplicate channels {channels} assigned for detector '{sdd_id}'. Please select unique peaks or manual values, or uncheck 'Active'.</font>"
                return
            
            # Linear fit: Energy = Gain * Channel + Offset
            # We sort both to ensure correct mapping (lower channel -> lower energy)
            sorted_channels = sorted(channels)
            sorted_energies = sorted(target_energies)
            
            gain, offset = calib_utils.calculate_calibration_params(sorted_channels, sorted_energies)
            new_calib[sdd_id] = {"gain": round(gain, 4), "offset": round(offset, 4)}
            summary_text += f" - {sdd_id}: Gain={gain:.3f}, Offset={offset:.1f}<br>"
        
        self.calibrations.update(new_calib)
        
        # Collect edges used and scan file
        edges_used = []
        for i in range(n_pts):
            name_val = self.point_configs[i]['name'].value
            if name_val == "Custom":
                energy_val = self.point_configs[i]['val'].value
                edges_used.append(f"Custom ({energy_val} eV)")
            else:
                edges_used.append(name_val)
        
        if self.data_pack:
            h5_path = self.data_pack['h5_file_path']
            norm = os.path.normpath(h5_path)
            parts = norm.split(os.sep)
            scan_file = os.path.join(parts[-2], parts[-1]) if len(parts) >= 2 else os.path.basename(h5_path)
        else:
            scan_file = "Unknown"
        
        if "_metadata" not in self.calibrations:
            self.calibrations["_metadata"] = {}
        self.calibrations["_metadata"]["scan_used"] = scan_file
        self.calibrations["_metadata"]["edges_used"] = edges_used
        
        if calib_utils.save_calibration(self.calibrations):
            self.status.value = summary_text + "<br><font color='green'><b>Successfully saved to sdd_calibration.json</b></font>"
        else:
            self.status.value = "<b>Status:</b> <font color='red'>Error saving to file.</font>"

    def on_export_clicked(self, b):
        if not self.current_spectra:
            self.status.value = "<b>Status:</b> <font color='red'>No spectra data loaded to export.</font>"
            return

        dp = self.data_pack or {}
        scan_name = dp.get('scan_name', 'scan')
        target_dir = dp.get('save_dir')
        if not target_dir or target_dir == 'N/A':
            h5_dir = dp.get('h5_dir', '')
            if not h5_dir or not os.path.isdir(h5_dir):
                if dp.get('h5_file_path') and os.path.exists(dp['h5_file_path']):
                    h5_dir = os.path.dirname(os.path.abspath(dp['h5_file_path']))
                else:
                    h5_dir = os.getcwd()
            try:
                from analyze_sgm_bsky_data import resolve_preprocessed_save_dir
                target_dir = resolve_preprocessed_save_dir(h5_dir)
            except Exception:
                target_dir = h5_dir

        default_name = f"{scan_name}_Calibration_XRF_Spectra.csv"

        save_path = None
        try:
            from alignment_utils import safe_filedialog_call, HAS_GUI
            try:
                from tkinter import filedialog
            except (ImportError, ModuleNotFoundError):
                filedialog = None
            func = getattr(filedialog, 'asksaveasfilename', 'asksaveasfilename') if filedialog else 'asksaveasfilename'
            save_path = safe_filedialog_call(
                func,
                title="Export SDD XRF Spectra (CSV)",
                initialdir=target_dir,
                initialfile=default_name,
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
        except Exception:
            save_path = None

        if not save_path:
            save_path = os.path.join(target_dir, default_name)

        if not save_path:
            self.status.value = "<b>Status:</b> Export cancelled."
            return

        # Ensure directory exists before writing
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        sorted_dets = sorted(self.current_spectra.keys())
        active_dets = [d for d in sorted_dets if self.detector_active.get(d, None) is None or self.detector_active[d].value]
        excluded_dets = [d for d in sorted_dets if d not in active_dets]

        # Check if calibration parameters exist
        has_calib = False
        calib_lines = []
        for d in sorted_dets:
            if d in self.calibrations and isinstance(self.calibrations[d], dict) and 'gain' in self.calibrations[d]:
                g = self.calibrations[d].get('gain', 1.0)
                o = self.calibrations[d].get('offset', 0.0)
                calib_lines.append(f"#   {d}: Gain={g:.4f}, Offset={o:.4f}")
                has_calib = True
            else:
                calib_lines.append(f"#   {d}: Uncalibrated (Default Gain=1.0, Offset=0.0)")

        # Target calibration points if configured
        n_pts = self.num_points.value if hasattr(self, 'num_points') else 0
        target_pts = []
        if n_pts > 0 and hasattr(self, 'point_configs'):
            for i in range(n_pts):
                p_name = self.point_configs[i]['name'].value
                p_val = self.point_configs[i]['val'].value
                target_pts.append(f"{p_name} ({p_val} eV)")

        # Build Metadata Header
        rows = [
            "# ========================================================",
            "# Canadian Light Source (CLS) - SGM Beamline (11ID-1)",
            "# SDD XRF Calibration Spectra Export",
            "# ========================================================",
            f"# Scan Name: {scan_name}",
            f"# Date: {dp.get('date', 'N/A')}",
            f"# Project: {dp.get('project', 'N/A')}",
            f"# Scan Type: {dp.get('scan_type', 'N/A')}",
            f"# Source File: {dp.get('h5_file_path', 'N/A')}",
            f"# Facility: Canadian Light Source (CLS)",
            f"# Beamline: Spherical Grating Monochromator (SGM) (11ID-1)",
            f"# Grating: {dp.get('grating', 'N/A')}",
            f"# Harmonic: {dp.get('harmonic', 'N/A')}",
            f"# Mirror Stripe: {dp.get('strip', 'N/A')}",
            f"# Polarization: {dp.get('polarization', 'N/A')}",
            f"# Exit Slit Gap: {dp.get('exit_slit_gap', 'N/A')}",
            f"# XPS Z: {dp.get('xps_z', 'N/A')}",
            f"# Time Per Map: {dp.get('time_per_map', 'N/A')}",
            f"# Coordinates: {dp.get('coordinates', 'N/A')}",
            f"# Command: {dp.get('command', 'N/A')}",
        ]

        if 'energies' in dp and len(dp['energies']) > 0:
            rows.append(f"# Total Scan Energies: {len(dp['energies'])}")
            rows.append(f"# Energy Range (eV): {dp['energies'][0]:.2f} to {dp['energies'][-1]:.2f}")

        rows.append(f"# Active SDD Detectors: {', '.join(active_dets) if active_dets else 'None'}")
        if excluded_dets:
            rows.append(f"# Excluded SDD Detectors: {', '.join(excluded_dets)}")

        if target_pts:
            rows.append(f"# Target Calibration Reference Peaks: {', '.join(target_pts)}")

        rows.append("# SDD Calibration Parameters (Energy = Gain * Channel + Offset):")
        rows.extend(calib_lines)
        # Column descriptions with explicit column numbers (matching plot_sgm_bsky_data format)
        rows.append("#")
        c_idx = 1
        rows.append(f"# Column {c_idx}: Channel (0-255)"); c_idx += 1
        for d in sorted_dets:
            rows.append(f"# Column {c_idx}: RAW_{d} (Counts)"); c_idx += 1
        rows.append(f"# Column {c_idx}: RAW_Average_SDD (All Detectors)"); c_idx += 1
        sel_label = "+".join(active_dets) if active_dets else "None"
        rows.append(f"# Column {c_idx}: RAW_Selected_Average_SDD ({sel_label})"); c_idx += 1
        if has_calib:
            for d in sorted_dets:
                c_dict = self.calibrations.get(d, {})
                g = c_dict.get('gain', 1.0)
                o = c_dict.get('offset', 0.0)
                rows.append(f"# Column {c_idx}: Energy_{d}_eV (Calibrated Energy in eV: Gain={g:.4f}, Offset={o:.4f})"); c_idx += 1
        rows.append("#")

        # Data Rows (256 channels) - purely numeric data, no text row overtop of columns
        for ch in range(256):
            counts = [self.current_spectra[d][ch] for d in sorted_dets]
            all_avg = np.mean(counts) if counts else 0.0
            active_counts = [self.current_spectra[d][ch] for d in active_dets] if active_dets else counts
            sel_avg = np.mean(active_counts) if active_counts else all_avg

            row_items = [str(ch)]
            for c in counts:
                row_items.append(f"{c:.2f}")
            row_items.append(f"{all_avg:.2f}")
            row_items.append(f"{sel_avg:.2f}")

            if has_calib:
                for d in sorted_dets:
                    c_dict = self.calibrations.get(d, {})
                    g = c_dict.get('gain', 1.0)
                    o = c_dict.get('offset', 0.0)
                    e_val = calib_utils.channel_to_energy(ch, g, o)
                    row_items.append(f"{e_val:.2f}")

            rows.append(",".join(row_items))

        try:
            with open(save_path, 'wb') as f:
                f.write("\r\n".join(rows).encode('utf-8-sig'))
            self.status.value = f"<b>Status:</b> <font color='green'>Successfully exported XRF spectra to:<br><b>{save_path}</b></font>"
            print(f"  -> [EXPORT] SDD XRF spectra successfully exported to: {save_path}")
        except Exception as e:
            self.status.value = f"<b>Status:</b> <font color='red'>Error saving CSV file: {e}</font>"
            print(f"  [Error] Failed to export XRF spectra: {e}")

def run_calibration(data_pack=None):
    gui = SDDCalibrationGUI(data_pack=data_pack)
    if data_pack:
        gui._apply_loaded_data_pack()
    display(gui.ui)

if __name__ == "__main__":
    run_calibration()
