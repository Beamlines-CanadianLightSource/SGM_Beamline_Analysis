import os
import sys
import io
from html import escape

# Prevent OpenMP duplicate runtime warnings from threadpoolctl / scikit-learn
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*OpenMP.*")
warnings.filterwarnings("ignore", module="threadpoolctl")

import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

import h5py
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_agg import FigureCanvasAgg
import ipywidgets as widgets
from IPython.display import display

try:
    import tkinter as tk
    from tkinter import messagebox, filedialog
except (ImportError, ModuleNotFoundError):
    tk = None
    messagebox = None
    filedialog = None

from alignment_utils import safe_filedialog_call, format_num_val, get_safe_save_path, HAS_GUI
from pca_xanes_analysis import resolve_pca_h5_path
from analyze_sgm_bsky_data import get_sdd_label
from analysis_output_utils import analysis_scan_directory
from cluster_xanes_analysis import _cluster_colormap, get_h5_metadata

def interactive_cluster_merger(h5_path, dataset_name='average'):
    """
    Provides an interactive Jupyter widget to select specific clusters and view/extract 
    their combined averaged XANES spectrum. Supports switching between different detectors,
    select all/clear all, non-blocking rendering, and overwrite-safe CSV saving.
    """
    if isinstance(h5_path, dict):
        if 'h5_path' in h5_path:
            h5_path = h5_path['h5_path']
        elif 'dataset' in h5_path and dataset_name == 'average':
            dataset_name = h5_path.get('dataset', 'average')

    h5_path = resolve_pca_h5_path(h5_path)
    if not h5_path or not os.path.exists(h5_path):
        print(f"Error: File not found: {h5_path}")
        return None

    # Retrieve all available datasets that have clustering results
    available_ds = []
    try:
        with h5py.File(h5_path, 'r') as f:
            if 'entry/pca_results' in f:
                for k in f['entry/pca_results'].keys():
                    if 'clustering' in f[f'entry/pca_results/{k}']:
                        available_ds.append(k)
    except Exception as e:
        print(f"Error inspecting {h5_path}: {e}")
        return None

    if not available_ds:
        print(f"Error: No clustering results found in {h5_path}. Run run_clustering_all_detectors first.")
        return None

    if dataset_name not in available_ds:
        dataset_name = available_ds[0]

    # --- UI Containers ---
    plot_img = widgets.Image(format='png', layout=widgets.Layout(width='750px', max_width='none', flex='0 0 auto', margin='4px 0'))
    status_out = widgets.Output()
    save_status = widgets.HTML(layout=widgets.Layout(width='100%', min_width='0'))
    cb_box = widgets.HBox([], layout=widgets.Layout(flex_flow='row wrap', margin='6px 0'))
    title_html = widgets.HTML()

    # State variables
    state = {
        'current_dataset': dataset_name,
        'h5_path': h5_path,
        'cluster_map': None,
        'n_clusters': None,
        'cluster_spectra': None,
        'cmap': None,
        'stack_flat': None,
        'energy': None,
        'x_axis': None,
        'y_axis': None,
        'checkboxes': [],
        'meta_header': [],
        'ipfy_mode': False,
        'i0_info': 'Yes'
    }

    def load_dataset_data(ds_name):
        try:
            with h5py.File(h5_path, 'r') as f:
                pca_path = f"entry/pca_results/{ds_name}/clustering"
                if pca_path not in f:
                    with status_out:
                        status_out.clear_output()
                        print(f"Error: Clustering results for '{ds_name}' not found.")
                    return False
                
                state['current_dataset'] = ds_name
                state['cluster_map'] = f[f"{pca_path}/cluster_map"][()]
                group = f[pca_path]
                inferred_count = int(np.max(state['cluster_map'])) + 1
                state['n_clusters'] = int(group.attrs.get('n_clusters', inferred_count))
                if state['n_clusters'] < max(inferred_count, 1):
                    raise ValueError("Invalid cluster count in clustering results.")
                state['cmap'] = _cluster_colormap(state['n_clusters'])
                
                meas = f['entry/measurement'] if 'entry/measurement' in f else f.get('measurement', None)
                if meas is None or ds_name not in meas:
                    with status_out:
                        status_out.clear_output()
                        print(f"Error: Measurement data for '{ds_name}' not found.")
                    return False

                stack = meas[ds_name][()]
                state['energy'] = meas["energy"][()]
                state['x_axis'] = meas["x"][()]
                state['y_axis'] = meas["y"][()]

                # IPFY Mode detection
                ipfy_val = meas.attrs.get('ipfy_mode', False)
                if isinstance(ipfy_val, (np.bool_, bool)):
                    state['ipfy_mode'] = bool(ipfy_val)
                elif isinstance(ipfy_val, (int, np.integer)):
                    state['ipfy_mode'] = bool(ipfy_val != 0)
                elif isinstance(ipfy_val, str):
                    state['ipfy_mode'] = (ipfy_val.strip().lower() == 'true')
                else:
                    state['ipfy_mode'] = False

                ny, nx, n_en = stack.shape
                state['stack_flat'] = stack.reshape(ny * nx, -1)
                labels = state['cluster_map'].flatten()
                state['cluster_spectra'] = np.array([
                    np.mean(state['stack_flat'][labels == c], axis=0)
                    if np.any(labels == c) else np.zeros(n_en)
                    for c in range(state['n_clusters'])
                ])

                # Metadata & Normalization
                meta = get_h5_metadata(h5_path)
                state['i0_info'] = f"Yes (I0 Source: {meta.get('i0_source', 'Unknown')})" if meta.get('normalized') == 'Yes' else "No (Raw Intensity)"
                
                state['meta_header'] = [
                    f"# Facility: Canadian Light Source (CLS)",
                    f"# Beamline: Spherical Grating Monochromator (SGM) (11ID-1)"
                ]
                meta_labels = [
                    ('scan_name', 'Scan Name'), ('date', 'Date'), ('project', 'Project'),
                    ('exit_slit_gap', 'Exit Slit Gap'), ('xps_z', 'XPS Z'),
                    ('time_per_image', 'Time Per Image'), ('i0_source', 'I0 Source')
                ]
                for key, label in meta_labels:
                    if key in meta and meta[key] and str(meta[key]).strip() not in ('N/A', 'None', ''):
                        val = meta[key]
                        if key in ('exit_slit_gap', 'xps_z'):
                            val = format_num_val(val)
                        state['meta_header'].append(f"# {label}: {val}")

                return True
        except Exception as e:
            with status_out:
                status_out.clear_output()
                print(f"Error loading {ds_name}: {e}")
            return False

    def update_plots(change=None):
        selected_c = [c for c, cb in state['checkboxes'] if cb.value]
        
        try:
            # Render offscreen via Agg so %matplotlib widget (ipympl) / VS Code Output never destroys the figure
            fig = Figure(figsize=(14, 8), dpi=120)
            FigureCanvasAgg(fig)
            grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.5))
            ax_map = fig.add_subplot(grid[:, 0])
            ax_spec = fig.add_subplot(grid[0, 1])
            ax_offset = fig.add_subplot(grid[1, 1])
            
            ds_label = get_sdd_label(state['current_dataset'], h5_path)
            ipfy = state.get('ipfy_mode', False)
            cmap = state['cmap']

            # --- Left: Cluster Map ---
            ax_map.set_facecolor('#e4e4e4')
            # Render unselected/all clusters as soft gray backdrop
            valid_mask = (state['cluster_map'] >= 0)
            if np.any(valid_mask):
                gray_map = np.ma.masked_where(~valid_mask, state['cluster_map'])
                ax_map.imshow(gray_map, cmap='Greys', alpha=0.18, interpolation='nearest',
                              extent=[state['x_axis'][0], state['x_axis'][-1], state['y_axis'][-1], state['y_axis'][0]])

            if selected_c:
                display_map = np.full_like(state['cluster_map'], fill_value=np.nan, dtype=float)
                for c in selected_c:
                    display_map[state['cluster_map'] == c] = c
                masked_map = np.ma.masked_invalid(display_map)
                ax_map.imshow(masked_map, cmap=cmap, vmin=0, vmax=max(state['n_clusters'] - 1, 1),
                              interpolation='nearest',
                              extent=[state['x_axis'][0], state['x_axis'][-1], state['y_axis'][-1], state['y_axis'][0]])

            sel_names = ", ".join([f"C{c+1}" for c in selected_c]) if selected_c else "None"
            ax_map.set_title(f"Cluster Map: {ds_label}\nSelected: [{sel_names}]", fontsize=9.5, fontweight='bold')
            ax_map.set_xlabel("X (mm)")
            ax_map.set_ylabel("Y (mm)")

            # Use the clustering display's per-cluster PFY conversion for IPFY waterfalls.
            spectra = state['cluster_spectra']
            if ipfy:
                waterfall_spectra = -spectra
                waterfall_spectra = waterfall_spectra + (
                    np.abs(np.min(waterfall_spectra, axis=1)) + 500
                )[:, None]
                for c in range(state['n_clusters']):
                    if not np.any(state['cluster_map'] == c):
                        waterfall_spectra[c] = 0
            else:
                waterfall_spectra = spectra
            spec_range = np.nanmax(waterfall_spectra) - np.nanmin(waterfall_spectra)
            offset_step = spec_range * 0.4 if spec_range > 0 else 1.0

            if selected_c:
                for c in selected_c:
                    ax_spec.plot(state['energy'], spectra[c], linewidth=1.5,
                                 color=cmap(c), label=f"Cluster {c+1}")
                    ax_offset.plot(state['energy'], waterfall_spectra[c] + c * offset_step,
                                   linewidth=1.5, color=cmap(c),
                                   label=f"Cluster {c+1}" + (f" (+{c * offset_step:.2g})" if c else ""))

                mask_flat = np.isin(state['cluster_map'].flatten(), selected_c)
                selected_pixels = state['stack_flat'][mask_flat]
                if len(selected_pixels) > 0:
                    merged_spec = np.mean(selected_pixels, axis=0)
                    ax_spec.plot(state['energy'], merged_spec, color='black', linewidth=2.2,
                                 label=f"Merged Average ({len(selected_c)} clusters)")
            else:
                for ax in (ax_spec, ax_offset):
                    ax.text(0.5, 0.5, "No clusters selected\nCheck one or more cluster boxes above",
                            transform=ax.transAxes, ha='center', va='center', color='#777', fontsize=10)
                    ax.set_ylim(-0.1, 1.0)

            for ax in (ax_spec, ax_offset):
                if selected_c:
                    ax.margins(y=0.08)
                    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1),
                              fontsize=1.5 * FontProperties(size='x-small').get_size_in_points(),
                              frameon=True)
                ax.set_xlim(state['energy'][0], state['energy'][-1])
                ax.set_xlabel("Energy (eV)")
                ax.grid(True, linestyle='--', alpha=0.5)
            ax_spec.set_ylabel("Intensity (original IPFY)" if ipfy else "Intensity")
            ax_spec.set_title(f"Actual intensity and merged average: {ds_label}\n[Normalized: {state.get('i0_info', 'Yes')}]", fontsize=9.5, fontweight='bold')
            ax_offset.set_ylabel("Intensity (waterfall offset)")
            ax_offset.set_title("Offset clusters (PFY, shifted)" if ipfy else "Offset clusters", fontsize=9.5, fontweight='bold')

            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
            buf.seek(0)
            plot_img.value = buf.read()
        except Exception as e:
            with status_out:
                status_out.clear_output()
                print(f"Plot rendering error: {e}")

    def on_select_all(b):
        for _, cb in state['checkboxes']:
            cb.unobserve(update_plots, names='value')
            cb.value = True
            cb.observe(update_plots, names='value')
        update_plots()

    def on_deselect_all(b):
        for _, cb in state['checkboxes']:
            cb.unobserve(update_plots, names='value')
            cb.value = False
            cb.observe(update_plots, names='value')
        update_plots()

    def run_save(b):
        selected_c = [c for c, cb in state['checkboxes'] if cb.value]
        if not selected_c:
            save_status.value = "<span style='color:#b00020;'>Error: No clusters selected to save.</span>"
            return

        mask_flat = np.isin(state['cluster_map'].flatten(), selected_c)
        merged_spec_orig = np.mean(state['stack_flat'][mask_flat], axis=0)
        
        cluster_str = "_".join([str(c+1) for c in selected_c])
        scan_name = os.path.splitext(os.path.basename(h5_path))[0]
        
        ipfy = state.get('ipfy_mode', False)
        data_to_save = {'Energy_eV': state['energy']}
        
        if ipfy:
            data_to_save[f'Merged_Clusters_{cluster_str}_Original'] = merged_spec_orig
            pfy_spec = -merged_spec_orig
            offset = np.abs(np.min(pfy_spec)) + 500
            data_to_save[f'Merged_Clusters_{cluster_str}_PFY'] = pfy_spec + offset
        else:
            data_to_save[f'Merged_Clusters_{cluster_str}'] = merged_spec_orig
        
        default_name = f"{scan_name}_{state['current_dataset']}_merged_clusters_{cluster_str}.csv"
        save_dir = str(analysis_scan_directory(h5_path))
        save_status.value = ""
        try:
            if HAS_GUI and filedialog is not None:
                save_path = safe_filedialog_call(
                    filedialog.asksaveasfilename,
                    title="Save Merged Spectrum",
                    initialdir=save_dir,
                    initialfile=default_name,
                    defaultextension=".csv"
                )
                if not save_path:
                    save_status.value = "Save cancelled or the file dialog could not be opened. No file saved."
                    return
            else:
                save_path = get_safe_save_path(save_dir, default_name)
                if not save_path:
                    save_status.value = "Save cancelled. No file saved."
                    return
            df = pd.DataFrame(data_to_save)
            header = list(state.get('meta_header', []))
            header.insert(0, f"# Scan Name: {scan_name}")
            header.insert(1, f"# Dataset Source: {state['current_dataset']}")
            header.insert(2, f"# Merged Clusters: {[c+1 for c in selected_c]}")
            header.insert(3, f"# Normalized: {state.get('i0_info', 'Yes')}")
            with open(save_path, 'w', newline='') as fh:
                fh.write("\n".join(header) + "\n")
                df.to_csv(fh, index=False, lineterminator='\n')
            absolute_path = os.path.abspath(save_path)
            save_status.value = (
                "<div style='white-space:normal; overflow-wrap:anywhere; word-break:break-word;'>"
                f"<b>Saved merged spectrum:</b><br><code>{escape(absolute_path)}</code></div>"
            )
        except Exception as e:
            save_status.value = f"<span style='color:#b00020;'>Save error: {escape(str(e))}</span>"

    def build_detector_ui(ds_name):
        if not load_dataset_data(ds_name):
            return

        unique_clusters = sorted([c for c in np.unique(state['cluster_map']) if c >= 0])
        state['checkboxes'] = []
        cb_widgets = []
        for c in unique_clusters:
            cb = widgets.Checkbox(value=True, description=f'Cluster {c+1}', indent=False, layout=widgets.Layout(width='auto', margin='2px 8px'))
            cb.observe(update_plots, names='value')
            state['checkboxes'].append((c, cb))
            cb_widgets.append(cb)
        
        cb_box.children = cb_widgets
        ds_label = get_sdd_label(ds_name, h5_path)
        title_html.value = (
            f"<div style='margin-bottom: 4px;'>"
            f"<b>Select Clusters to Merge:</b> <span style='color: #2b579a; font-weight:600;'>[{ds_label}]</span> "
            f"<span style='color: #555;'>({state.get('i0_info', 'Yes')})</span>"
            f"</div>"
        )
        update_plots()

    # --- Header Controls ---
    ds_dropdown = widgets.Dropdown(
        options=[(get_sdd_label(d, h5_path), d) for d in available_ds],
        value=dataset_name,
        description='Detector:',
        layout=widgets.Layout(width='240px')
    )

    def on_ds_change(change):
        if change['new'] != change['old']:
            build_detector_ui(change['new'])

    ds_dropdown.observe(on_ds_change, names='value')

    btn_all = widgets.Button(description="Select All", button_style='info', icon='check-square', layout=widgets.Layout(width='120px'))
    btn_all.on_click(on_select_all)

    btn_none = widgets.Button(description="Clear All", button_style='', icon='square', layout=widgets.Layout(width='120px'))
    btn_none.on_click(on_deselect_all)

    save_btn = widgets.Button(description="Save Merged Spectrum", button_style='success', icon='save', layout=widgets.Layout(width='200px'))
    save_btn.on_click(run_save)

    top_bar = widgets.HBox([ds_dropdown, btn_all, btn_none, save_btn], layout=widgets.Layout(margin='0 0 6px 0'))
    
    main_ui = widgets.VBox([
        top_bar,
        title_html,
        cb_box,
        widgets.Box([plot_img], layout=widgets.Layout(width='100%', overflow='auto')),
        save_status,
        status_out
    ], layout=widgets.Layout(border='1px solid #ddd', padding='10px', border_radius='6px', margin='10px 0'))

    # Build initial detector UI and render exactly once
    build_detector_ui(dataset_name)
    display(main_ui)
    return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python interactive_cluster_merger.py [h5_file_path] [dataset_name]")
    else:
        interactive_cluster_merger(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'average')
