import numpy as np
from legacy_sgm_sources import read_sdd_source, sdd_source_exists
print("\n[VERSION] Dashboard Engine v2.7 (GLOBAL SYNCED SLIDERS)\n")
import matplotlib.pyplot as plt
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.transforms import Bbox
import sys
import os
import csv
import re
from html import escape
import traceback
import sys

# GLOBAL REGISTRY to prevent reference loss in Jupyter
_GLOBAL_SUMMARY_DASH = None
_GLOBAL_SYNC_OBJ = None

try:
    import tkinter as tk
    from tkinter import messagebox, simpledialog, filedialog, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    HAS_TK = True
except (ImportError, ModuleNotFoundError):
    tk = None
    messagebox = None
    simpledialog = None
    filedialog = None
    ttk = None
    FigureCanvasTkAgg = None
    NavigationToolbar2Tk = None
    HAS_TK = False

from analyze_sgm_bsky_data import (
    analyze_sgm_bsky_data, extract_sample_name, resolve_sample_name, build_scan_filename_base,
    get_sdd_names_map, get_sdd_label, SDD_NAMES_PRE_2026_08_12, SDD_NAMES_POST_2026_08_12,
    resolve_preprocessed_save_dir
)
from alignment_utils import (
    grid_interpolate_map, get_safe_save_path, get_tk_root, get_masked_triangulation,
    safe_filedialog_call, console_log, safe_metadata_dialog_call, format_num_val,
    HAS_GUI, safe_messagebox_showinfo, safe_messagebox_showerror, safe_messagebox_showwarning,
    safe_messagebox_askyesno, safe_simpledialog_askstring, show_custom_dialog
)
import sdd_calibration_utils as sdd_calib
import sdd_element_roi_utils as elem_roi_utils
try:
    from sf import sf, sf_init
    HAS_SF = True
    try: sf_init()
    except Exception as _e_sf: print(f"  [SF Init Warning] {_e_sf}")
except ImportError:
    HAS_SF = False
import mplcursors
from matplotlib.widgets import RectangleSelector, Button, PolygonSelector, Slider, SpanSelector, CheckButtons
from matplotlib.path import Path
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.signal import savgol_filter, convolve2d
import ipywidgets as widgets
from IPython.display import display
from IPython import get_ipython
import io
import time
from scipy.interpolate import griddata, RegularGridInterpolator
try:
    from skimage import restoration
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# Global to track double-click timing for backends that don't support event.dblclick
_LAST_CLICK_TIME = 0
_CLICK_THRESHOLD = 0.4 # seconds

try:
    import win32clipboard
    from PIL import Image
    HAS_CLIPBOARD = True
except ImportError:
    HAS_CLIPBOARD = False

def _show_clipboard_error(msg):
    """Shows a popup error if clipboard fails, as prints can be missed in notebooks."""
    try:
        from tkinter import messagebox
        import tkinter as tk
        root = get_tk_root(); root.attributes("-topmost", True)
        messagebox.showerror("Clipboard Error", msg)
    except:
        print(f"\n[Clipboard Error] {msg}")

def _mark_hover_annotation(selection):
    selection.annotation.set_gid("sgm-hover")


def _copy_fig_to_clipboard(fig, ax=None):
    """Internal helper to copy a figure or specific axis to the Windows clipboard."""
    if not HAS_CLIPBOARD:
        _show_clipboard_error("The 'pywin32' library is missing.\n\nPlease run the following in a terminal or notebook cell to enable copying:\n\npip install pywin32")
        return
    
    hover_annotations = [
        (artist, artist.get_visible())
        for artist in fig.findobj(lambda artist: artist.get_gid() == "sgm-hover")
    ]
    try:
        for annotation, _ in hover_annotations:
            annotation.set_visible(False)
        buf = io.BytesIO()
        if ax is not None:
            # Re-draw to ensure renderer is available
            fig.canvas.draw()
            # A click can select the overlay axis; include its twin's title and labels too.
            renderer = fig.canvas.get_renderer()
            boxes = [axis.get_tightbbox(renderer)
                     for axis in ax._twinned_axes.get_siblings(ax) if axis.get_visible()]
            extent = Bbox.union([box for box in boxes if box is not None]).transformed(fig.dpi_scale_trans.inverted())
            # Save just that extent
            fig.savefig(buf, format='png', bbox_inches=extent, dpi=150)
        else:
            # Save the entire figure
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        
        buf.seek(0)
        img = Image.open(buf)
        
        # Convert to Device Independent Bitmap (DIB) for Windows clipboard
        output = io.BytesIO()
        img.convert("RGB").save(output, "BMP")
        data = output.getvalue()[14:] # Remove BMP file header
        output.close()
        
        win32clipboard.OpenClipboard()
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, data)
        win32clipboard.CloseClipboard()
        label = "Subplot" if ax else "Full Figure"
        print(f"  [Clipboard] Successfully copied {label} to clipboard.")
    except Exception as e:
        print(f"  [Clipboard] Error during copy: {e}")
    finally:
        for annotation, visible in hover_annotations:
            annotation.set_visible(visible)
        if hover_annotations:
            fig.canvas.draw_idle()

def _on_dashboard_click(event):
    """Global double-click handler for all dashboard figures."""
    global _LAST_CLICK_TIME
    curr_time = time.time()
    
    # Check both the standard dblclick flag and our manual timer
    if event.dblclick or (curr_time - _LAST_CLICK_TIME < _CLICK_THRESHOLD):
        # Reset timer to prevent triple-clicks from triggering double-clicks twice
        _LAST_CLICK_TIME = 0
        _copy_fig_to_clipboard(event.canvas.figure, ax=event.inaxes)
    else:
        _LAST_CLICK_TIME = curr_time

# --- CRITICAL STABILITY PATCH ---
# Fixes AttributeError: 'NoneType' object has no attribute 'xdata' 
# occurring in Matplotlib during interactive events when _prev_event is None.
import copy
import matplotlib.widgets as mwidgets
if hasattr(mwidgets, '_SelectorWidget'):
    _orig_clean_event = mwidgets._SelectorWidget._clean_event
    def _safe_clean_event(self, event):
        if event is None:
            return None
        if getattr(event, 'xdata', None) is None:
            prev = getattr(self, '_prev_event', None)
            if prev is not None:
                event = prev
            else:
                return event
        else:
            try:
                event = copy.copy(event)
            except Exception:
                pass
        try:
            xdata, ydata = self._get_data(event)
            if event is not None:
                event.xdata = xdata
                event.ydata = ydata
                self._prev_event = event
        except Exception:
            pass
        return event

    mwidgets._SelectorWidget._clean_event = _safe_clean_event
# --------------------------------

# Increase the figure limit to avoid warnings in notebooks with many plots
plt.rcParams['figure.max_open_warning'] = 50

# Human-readable names for SDD and MCC channels (post Aug 12, 2026 default; dynamically resolved per scan date via get_sdd_label)
SDD_NAMES = dict(SDD_NAMES_POST_2026_08_12)

MCC_NAMES = {
    1: "Au Mesh I0 (mcc1)",
    2: "Photodiode (mcc2)",
    3: "Auxiliary (mcc3)",
    4: "TEY of Sample (mcc4)"
}

# --- GUI Helpers ---
# Removed local get_safe_save_path - now imported from alignment_utils

def format_norm_title(main_title, scan_name=None, roi_label=None, i0_src=None):
    """
    Formats plot titles for spectra into clean, compact text.
    Extracts and displays the human-meaningful sample name rather than raw file identifiers.
    The I0 source is omitted from the title per user preference (already shown in console & legend).
    """
    display_name = extract_sample_name(scan_name) if scan_name else None
    if not display_name:
        display_name = scan_name
        
    header = f"{main_title} ({roi_label})" if roi_label else main_title
    if display_name:
        if len(header) + len(display_name) > 40:
            return f"{header}\n{display_name}"
        else:
            return f"{header}: {display_name}"
    return header


if HAS_TK and simpledialog is not None:
    class MetadataDialog(simpledialog.Dialog):
        def __init__(self, parent, title, initial_data=None):
            self.initial_data = initial_data or {}
            super().__init__(parent, title)

        def body(self, master):
            fields = [
                ("Sample Name", "Name"),
                ("Sample Formula", "Formula"),
                ("Authors", "Authors"),
                ("Affiliation", "Affiliation"),
                ("Element", "Element"),
                ("Edge", "Edge"),
                ("Preparation Method", "Prep"),
                ("Calibrated To", "Calib"),
                ("Temperature", "Temp"),
                ("Scan Mode", "Mode"),
                ("Chamber Conditions", "Chamber"),
                ("Spot Size", "SpotSize"),
                ("Comments", "Comments")
            ]
            self.entries = {}
            for i, (label_text, key) in enumerate(fields):
                tk.Label(master, text=f"{label_text}:").grid(row=i, column=0, sticky='w', padx=5, pady=2)
                entry = tk.Entry(master, width=40)
                entry.grid(row=i, column=1, padx=5, pady=2)
                if self.initial_data.get(key):
                    entry.insert(0, self.initial_data[key])
                self.entries[key] = entry
            return self.entries["Name"]

        def apply(self):
            self.result = {key: (entry.get() or "N/A") for key, entry in self.entries.items()}
else:
    class MetadataDialog:
        def __init__(self, *args, **kwargs):
            self.result = None

if HAS_TK and tk is not None:
    class ExternalI0PreviewDialog(tk.Toplevel):
        def __init__(self, parent, dataframe, default_e_col, default_i_col):
            super().__init__(parent)
            self.title("External I0 Selection & Processing")
            self.df = dataframe.copy()
            
            # Ensure mcc1 column is clearly displayed as 'Au Mesh I0 (mcc1)'
            renamed_cols = {}
            for c in self.df.columns:
                if str(c).lower() == 'mcc1':
                    renamed_cols[c] = 'Au Mesh I0 (mcc1)'
            if renamed_cols:
                self.df = self.df.rename(columns=renamed_cols)
                if default_i_col in renamed_cols:
                    default_i_col = renamed_cols[default_i_col]
                if default_e_col in renamed_cols:
                    default_e_col = renamed_cols[default_e_col]

            self.result = None
            
            self.protocol("WM_DELETE_WINDOW", self.on_cancel)
            self.attributes("-topmost", True)
            try:
                self.deiconify()
                self.lift()
                self.focus_force()
            except Exception:
                pass
            
            self.i0_calib_enabled = tk.BooleanVar(value=False)
            self.i0_energy_shift = tk.DoubleVar(value=0.0)
            
            # Constant Offset variables
            self.do_const_offset = tk.BooleanVar(value=False)
            self.i0_const_offset = tk.DoubleVar(value=0.0)
            
            # Optical Density (SF) variables
            self.do_od_divide = tk.BooleanVar(value=False)
            self.od_compound = tk.StringVar(value="BN")
            self.od_density = tk.DoubleVar(value=2.1)
            self.od_thickness = tk.DoubleVar(value=0.1)
            self.do_autoscale = tk.BooleanVar(value=True)
            
            # UI Setup
            ctrl_frame = tk.Frame(self)
            ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
            
            columns = list(self.df.columns)
            
            tk.Label(ctrl_frame, text="Energy Column (X):").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.cb_e = ttk.Combobox(ctrl_frame, values=columns, state="readonly", width=30)
            if default_e_col in columns: self.cb_e.set(default_e_col)
            self.cb_e.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            self.cb_e.bind("<<ComboboxSelected>>", self.update_plot)
            
            tk.Label(ctrl_frame, text="Intensity Column (Y):").grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.cb_i = ttk.Combobox(ctrl_frame, values=columns, state="readonly", width=30)
            if default_i_col in columns: self.cb_i.set(default_i_col)
            self.cb_i.grid(row=1, column=1, padx=5, pady=5, sticky='w')
            self.cb_i.bind("<<ComboboxSelected>>", self.update_plot)
            
            # Smoothing UI
            smooth_frame = tk.LabelFrame(ctrl_frame, text="Smoothing (Savitzky-Golay)")
            smooth_frame.grid(row=2, column=0, columnspan=2, padx=5, pady=4, sticky="ew")
            
            self.do_smooth = tk.BooleanVar(value=False)
            self.chk_smooth = tk.Checkbutton(smooth_frame, text="Enable Smoothing", variable=self.do_smooth, command=self.update_plot)
            self.chk_smooth.grid(row=0, column=0, padx=5, pady=4)
            
            tk.Label(smooth_frame, text="Window Size (odd):").grid(row=0, column=1, padx=5, pady=4)
            self.spin_window = ttk.Spinbox(smooth_frame, from_=3, to=1001, increment=2, width=5, command=self.update_plot)
            self.spin_window.set(11)
            self.spin_window.grid(row=0, column=2, padx=5, pady=4)
            self.spin_window.bind("<Return>", self.update_plot)
            
            # Energy Calibration UI (External I0 Only)
            calib_frame = tk.LabelFrame(ctrl_frame, text="I0 Energy Calibration")
            calib_frame.grid(row=3, column=0, columnspan=2, padx=5, pady=4, sticky="ew")
            
            self.chk_calib = tk.Checkbutton(calib_frame, text="Enable Energy Calibration", variable=self.i0_calib_enabled, command=self.update_plot)
            self.chk_calib.grid(row=0, column=0, padx=5, pady=4)
            
            tk.Label(calib_frame, text="Shift (eV):").grid(row=0, column=1, padx=5, pady=4)
            self.ent_calib = ttk.Entry(calib_frame, textvariable=self.i0_energy_shift, width=10)
            self.ent_calib.grid(row=0, column=2, padx=5, pady=4)
            self.ent_calib.bind("<Return>", self.update_plot)
            self.ent_calib.bind("<FocusOut>", self.update_plot)
            
            # Constant Modification UI (Add, Multiply, Divide)
            const_frame = tk.LabelFrame(ctrl_frame, text="I0 Constant Modification")
            const_frame.grid(row=4, column=0, columnspan=2, padx=5, pady=4, sticky="ew")
            
            self.do_const_offset = tk.BooleanVar(value=False)
            self.i0_const_offset = tk.DoubleVar(value=0.0)
            self.const_op = tk.StringVar(value="Add")
            
            self.chk_const = tk.Checkbutton(
                const_frame, text="Apply Constant:",
                variable=self.do_const_offset, command=self.update_plot,
                font=('TkDefaultFont', 9, 'bold')
            )
            self.chk_const.grid(row=0, column=0, padx=5, pady=3, sticky="w")
            
            self.cb_const_op = ttk.Combobox(const_frame, textvariable=self.const_op, values=["Add", "Multiply", "Divide"], state="readonly", width=9)
            self.cb_const_op.set("Add")
            self.cb_const_op.grid(row=0, column=1, padx=4, pady=3, sticky="w")
            self.cb_const_op.bind("<<ComboboxSelected>>", self._on_const_op_change)
            
            tk.Label(const_frame, text="Value:").grid(row=0, column=2, padx=(8, 2), pady=3, sticky="w")
            self.ent_const = ttk.Entry(const_frame, textvariable=self.i0_const_offset, width=10)
            self.ent_const.grid(row=0, column=3, padx=2, pady=3, sticky="w")
            self.ent_const.bind("<Return>", self._on_const_return)
            self.ent_const.bind("<FocusOut>", self.update_plot)
            self.ent_const.bind("<KeyRelease>", self._on_const_key)
            
            self.lbl_const_formula = tk.Label(const_frame, text="(I0' = I0 + C)", font=('TkDefaultFont', 8, 'italic'), fg='gray')
            self.lbl_const_formula.grid(row=0, column=4, padx=6, pady=3, sticky="w")

            # Optical Density (SF) Correction UI
            od_frame = tk.LabelFrame(ctrl_frame, text="Compound Optical Density (SF) Correction")
            od_frame.grid(row=5, column=0, columnspan=2, padx=5, pady=4, sticky="ew")
            
            self.chk_od = tk.Checkbutton(od_frame, text="Divide I0 by Optical Density (OD)", variable=self.do_od_divide, command=self.update_plot, font=('TkDefaultFont', 9, 'bold'))
            self.chk_od.grid(row=0, column=0, columnspan=4, padx=5, pady=2, sticky="w")
            
            tk.Label(od_frame, text="Compound:").grid(row=1, column=0, padx=5, pady=2, sticky="w")
            self.ent_compound = ttk.Entry(od_frame, textvariable=self.od_compound, width=10)
            self.ent_compound.grid(row=1, column=1, padx=5, pady=2, sticky="w")
            self.ent_compound.bind("<Return>", self.update_plot)
            self.ent_compound.bind("<FocusOut>", self.update_plot)
            
            tk.Label(od_frame, text="Density (g/cm³):").grid(row=1, column=2, padx=5, pady=2, sticky="w")
            self.ent_density = ttk.Entry(od_frame, textvariable=self.od_density, width=8)
            self.ent_density.grid(row=1, column=3, padx=5, pady=2, sticky="w")
            self.ent_density.bind("<Return>", self.update_plot)
            self.ent_density.bind("<FocusOut>", self.update_plot)
            
            tk.Label(od_frame, text="Thickness (µm):").grid(row=2, column=0, padx=5, pady=2, sticky="w")
            self.ent_thickness = ttk.Entry(od_frame, textvariable=self.od_thickness, width=10)
            self.ent_thickness.grid(row=2, column=1, padx=5, pady=2, sticky="w")
            self.ent_thickness.bind("<Return>", self.update_plot)
            self.ent_thickness.bind("<FocusOut>", self.update_plot)

            self.chk_autoscale = tk.Checkbutton(od_frame, text="Auto-scale modified I0 magnitude to match starting I0", variable=self.do_autoscale, command=self.update_plot)
            self.chk_autoscale.grid(row=2, column=2, columnspan=2, padx=5, pady=2, sticky="w")

            # Status / Error Label
            self.lbl_status = tk.Label(ctrl_frame, text="", fg="red", font=('TkDefaultFont', 9, 'italic'))
            self.lbl_status.grid(row=6, column=0, columnspan=2, padx=5, pady=2, sticky="w")

            btn_frame = tk.Frame(ctrl_frame)
            btn_frame.grid(row=0, column=2, rowspan=7, padx=20, sticky="n")
            
            tk.Button(btn_frame, text="Apply", command=self.on_apply, width=15, bg='lightgreen').pack(pady=4)
            tk.Button(btn_frame, text="Cancel", command=self.on_cancel, width=15, bg='lightcoral').pack(pady=4)
            
            # Plot Setup
            self.fig = Figure(figsize=(7, 5))
            self.canvas = FigureCanvasTkAgg(self.fig, master=self)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            
            toolbar = NavigationToolbar2Tk(self.canvas, self)
            toolbar.update()
            
            self.update_plot()
            
        def _on_const_op_change(self, event=None):
            op = self.cb_const_op.get()
            if op == "Multiply":
                self.lbl_const_formula.config(text="(I0' = I0 * C)")
                try:
                    if float(self.ent_const.get()) == 0.0:
                        self.i0_const_offset.set(1.0)
                except Exception:
                    pass
            elif op == "Divide":
                self.lbl_const_formula.config(text="(I0' = I0 / C)")
                try:
                    if float(self.ent_const.get()) == 0.0:
                        self.i0_const_offset.set(1.0)
                except Exception:
                    pass
            else:
                self.lbl_const_formula.config(text="(I0' = I0 + C)")
            self.update_plot()

        def _on_const_key(self, event=None):
            if self.do_const_offset.get():
                self.update_plot()

        def _on_const_return(self, event=None):
            try:
                val = float(self.ent_const.get())
                if not self.do_const_offset.get():
                    self.do_const_offset.set(True)
            except Exception:
                pass
            self.update_plot()

        def update_plot(self, event=None):
            self.lbl_status.config(text="")
            e_col = self.cb_e.get()
            i_col = self.cb_i.get()
            
            self.fig.clear()
            
            if e_col and i_col:
                x = self.df[e_col].values
                y = self.df[i_col].values
                
                idx = np.argsort(x)
                x_sorted = np.array(x[idx], dtype=float)
                y_sorted = np.array(y[idx], dtype=float)
                
                self.x_final = x_sorted
                y_proc = np.copy(y_sorted)
                
                if self.do_smooth.get():
                    try:
                        w = int(self.spin_window.get())
                        if w % 2 == 0: w += 1
                        if w < 3: w = 3
                        
                        if len(y_sorted) >= w:
                            y_proc = savgol_filter(y_sorted, window_length=w, polyorder=2)
                    except Exception as e:
                        self.lbl_status.config(text=f"Smoothing error: {e}")

                const_val = 0.0
                const_op = self.cb_const_op.get() if hasattr(self, 'cb_const_op') else "Add"
                if self.do_const_offset.get():
                    try:
                        const_val = float(self.ent_const.get())
                        if const_op == "Multiply":
                            y_proc = y_proc * const_val
                        elif const_op == "Divide":
                            if const_val != 0.0:
                                y_proc = y_proc / const_val
                            else:
                                self.lbl_status.config(text="Constant division error: Cannot divide by zero")
                        else:
                            y_proc = y_proc + const_val
                    except (ValueError, TypeError):
                        pass
                    except Exception as e:
                        self.lbl_status.config(text=f"Constant modification error: {e}")

                od_vals = None
                od_error = None
                compound_str = self.od_compound.get().strip()
                
                if self.do_od_divide.get():
                    if not HAS_SF:
                        self.lbl_status.config(text="Warning: sf.py module or Henke database not available.")
                    elif compound_str:
                        try:
                            d_val = float(self.od_density.get())
                            t_val = float(self.od_thickness.get())
                            # Calculate Optical Density using sf module
                            od_raw = sf(compound_str, x_sorted, result_type='od', density=d_val, thickness=t_val)
                            if od_raw is not None:
                                od_vals = np.array(od_raw, dtype=float)
                                od_vals_safe = np.maximum(od_vals, 1e-12)
                                y_od_div = y_proc / od_vals_safe
                                
                                if self.do_autoscale.get():
                                    mean_orig = np.nanmean(y_proc)
                                    mean_div = np.nanmean(y_od_div)
                                    if mean_div != 0 and not np.isnan(mean_div):
                                        scale_factor = mean_orig / mean_div
                                        y_od_div = y_od_div * scale_factor
                                y_proc = y_od_div
                            else:
                                od_error = f"Invalid compound formula '{compound_str}'"
                        except Exception as ex:
                            od_error = f"OD calculation error: {ex}"
                            
                if od_error:
                    self.lbl_status.config(text=od_error)
                    
                self.y_final = y_proc

                # Layout subplots
                if self.do_od_divide.get() and od_vals is not None:
                    gs = self.fig.add_gridspec(2, 1, height_ratios=[1.5, 1], hspace=0.15)
                    ax_top = self.fig.add_subplot(gs[0, 0])
                    ax_bot = self.fig.add_subplot(gs[1, 0], sharex=ax_top)
                    
                    # Top Subplot: Original vs Modified I0
                    ax_top.plot(x_sorted, y_sorted, color='gray', alpha=0.5, label='Raw I0')
                    
                    mod_desc = []
                    if self.do_smooth.get():
                        mod_desc.append(f"Smoothed (w={self.spin_window.get()})")
                    if self.do_const_offset.get() and const_val != 0.0:
                        if const_op == "Multiply":
                            mod_desc.append(f"Scale: *{const_val:.4g}")
                        elif const_op == "Divide":
                            mod_desc.append(f"Scale: /{const_val:.4g}")
                        else:
                            mod_desc.append(f"Offset: {const_val:+.4g}")
                    mod_desc.append(f"OD-Div ({compound_str})")
                    top_label = " & ".join(mod_desc) if mod_desc else "Modified I0"
                    
                    ax_top.plot(x_sorted, y_proc, 'b.-', label=top_label, linewidth=1.5)
                        
                    if self.i0_calib_enabled.get():
                        try:
                            shift = float(self.i0_energy_shift.get())
                            ax_top.plot(x_sorted + shift, y_proc, 'r--', alpha=0.7, label=f'Shifted ({shift:+.2f} eV)')
                        except: pass
                        
                    ax_top.set_ylabel(i_col)
                    if self.do_const_offset.get() and const_val != 0.0:
                        if const_op == "Multiply":
                            title_extra = f", Scale: *{const_val:.4g}"
                        elif const_op == "Divide":
                            title_extra = f", Scale: /{const_val:.4g}"
                        else:
                            title_extra = f", Offset: {const_val:+.4g}"
                    else:
                        title_extra = ""
                    ax_top.set_title(f"I0 Preview: {i_col} (OD Divided by {compound_str}{title_extra})")
                    ax_top.legend(loc='upper right', fontsize=8)
                    ax_top.grid(True, linestyle='--', alpha=0.6)
                    plt.setp(ax_top.get_xticklabels(), visible=False)
                    
                    # Bottom Subplot: Optical Density curve
                    ax_bot.plot(x_sorted, od_vals, color='#2ca02c', linewidth=1.8, label=f"OD ({compound_str})")
                    ax_bot.set_xlabel(f"{e_col} (eV)")
                    ax_bot.set_ylabel("Optical Density")
                    ax_bot.legend(loc='upper right', fontsize=8)
                    ax_bot.grid(True, linestyle='--', alpha=0.6)
                else:
                    ax = self.fig.add_subplot(111)
                    is_modified = self.do_smooth.get() or self.do_const_offset.get()
                    
                    if is_modified:
                        # Show Raw I0 in gray and Modified I0 in blue for instant visual comparison
                        ax.plot(x_sorted, y_sorted, color='gray', alpha=0.5, label='Raw I0')
                        
                        mod_desc = []
                        if self.do_smooth.get():
                            mod_desc.append(f"Smoothed (w={self.spin_window.get()})")
                        if self.do_const_offset.get():
                            if const_op == "Multiply":
                                mod_desc.append(f"Scale: *{const_val:.4g}")
                            elif const_op == "Divide":
                                mod_desc.append(f"Scale: /{const_val:.4g}")
                            else:
                                mod_desc.append(f"Offset: {const_val:+.4g}")
                        
                        mod_label = "Modified I0 (" + ", ".join(mod_desc) + ")"
                        ax.plot(x_sorted, y_proc, 'b.-', label=mod_label, linewidth=1.5)
                        ax.legend(loc='best', fontsize=8)
                    else:
                        ax.plot(x_sorted, y_proc, 'b.-', label='I0')
                        
                    ax.set_xlabel(e_col)
                    ax.set_ylabel(i_col)
                    
                    title_mods = []
                    if self.do_const_offset.get():
                        if const_op == "Multiply":
                            title_mods.append(f"Scale: *{const_val:.4g}")
                        elif const_op == "Divide":
                            title_mods.append(f"Scale: /{const_val:.4g}")
                        else:
                            title_mods.append(f"Offset: {const_val:+.4g}")
                    if self.do_smooth.get():
                        title_mods.append("Smoothed")
                    if self.i0_calib_enabled.get():
                        try:
                            shift = float(self.i0_energy_shift.get())
                            title_mods.append(f"Shift: {shift:+.2f} eV")
                        except: pass
                    
                    title_str = f"Preview: {i_col} vs {e_col}"
                    if title_mods:
                        title_str += f" ({', '.join(title_mods)})"
                    ax.set_title(title_str)
                    ax.grid(True, linestyle='--', alpha=0.6)
                    
                    if self.i0_calib_enabled.get():
                        try:
                            shift = float(self.i0_energy_shift.get())
                            ax.plot(x_sorted + shift, y_proc, 'r--', alpha=0.7, label=f'Shifted ({shift:+.2f} eV)')
                            ax.legend(loc='best', fontsize=8)
                        except: pass
                
            try:
                self.fig.tight_layout()
            except Exception:
                self.fig.subplots_adjust(top=0.92, bottom=0.12, left=0.12, right=0.95, hspace=0.25)
            self.canvas.draw()
            
        def _close_dialog(self):
            try:
                self.grab_release()
            except Exception:
                pass
            try:
                self.withdraw()
                self.update()
            except Exception:
                pass
            try:
                self.destroy()
            except Exception:
                pass
            try:
                if self.master:
                    self.master.update()
            except Exception:
                pass
            try:
                self.quit()
            except Exception:
                pass

        def on_apply(self):
            smoothed_str = f" (Smoothed w={self.spin_window.get()})" if self.do_smooth.get() else ""
            const_str = ""
            c_val = 0.0
            c_op = self.cb_const_op.get() if hasattr(self, 'cb_const_op') else "Add"
            if self.do_const_offset.get():
                try:
                    c_val = float(self.ent_const.get())
                    if c_op == "Multiply":
                        const_str = f" (* Constant: {c_val:.4g})"
                    elif c_op == "Divide":
                        const_str = f" (/ Constant: {c_val:.4g})"
                    else:
                        const_str = f" (+ Constant: {c_val:+.4g})"
                except Exception:
                    pass
            self.const_val = c_val
            self.const_op = c_op
            shift_str = f" (Energy Shift: {self.i0_energy_shift.get():+.2f} eV)" if self.i0_calib_enabled.get() else ""
            od_str = ""
            if self.do_od_divide.get():
                c_str = self.od_compound.get().strip()
                d_str = self.od_density.get()
                t_str = self.od_thickness.get()
                scale_str = " auto-scaled" if self.do_autoscale.get() else ""
                od_str = f" (Divided by OD: {c_str} density={d_str} g/cm^3 thickness={t_str} um{scale_str})"
            if c_val != 0.0:
                if c_op == "Multiply":
                    console_log(f"[I0 Preview] Constant multiplication applied: *{c_val:.4g}")
                elif c_op == "Divide":
                    console_log(f"[I0 Preview] Constant division applied: /{c_val:.4g}")
                else:
                    console_log(f"[I0 Preview] Constant offset applied: {c_val:+.4g}")
                
            self.result = (
                self.cb_e.get(), 
                self.cb_i.get(), 
                self.x_final, 
                self.y_final, 
                smoothed_str + const_str + shift_str + od_str, 
                self.i0_calib_enabled.get(), 
                self.i0_energy_shift.get(),
                c_val,
                c_op
            )
            self._close_dialog()
            
        def on_cancel(self):
            self.result = None
            self._close_dialog()
else:
    class ExternalI0PreviewDialog:
        def __init__(self, *args, **kwargs):
            self.result = None


def save_csv_idl(path, rows, exclusive=False):
    """Reliable binary write for IDL & Excel compatibility (no trailing newline, UTF-8 BOM encoded)."""
    try:
        data_bytes = "\r\n".join(rows).encode('utf-8-sig')
        with open(path, 'xb' if exclusive else 'wb') as f:
            f.write(data_bytes)
        print(f"  -> [SAVE] CSV Exported: {path}")
    except Exception as e:
        print(f"Error saving {path}: {e}", file=sys.stderr)
        raise e

def format_auto_element_roi_metadata(auto_roi_meta, fallback_element=None, fallback_edge=None, fallback_n_sigma=2.0):
    """Formats auto element ROI fitting details as a list of comment rows for CSV headers."""
    if auto_roi_meta:
        elem = auto_roi_meta.get('element') or fallback_element or 'N/A'
        edge = auto_roi_meta.get('edge') or fallback_edge or 'N/A'
        th_e = auto_roi_meta.get('theoretical_ev')
        th_str = f"{th_e:.1f} eV" if th_e is not None else "N/A"
        fit_d = auto_roi_meta.get('fit_details', {})
        pk_c = fit_d.get('peak_center_ev')
        pk_str = f"{pk_c:.1f} eV" if pk_c is not None else "N/A"
        offset_val = (pk_c - th_e) if (pk_c is not None and th_e is not None) else None
        off_str = f"{offset_val:+.1f} eV" if offset_val is not None else "N/A"
        fwhm_val = fit_d.get('fwhm_ev')
        fwhm_str = f"{fwhm_val:.1f} eV" if fwhm_val is not None else "N/A"
        sig_val = fit_d.get('sigma_ev')
        sig_str = f"{sig_val:.1f} eV" if sig_val is not None else "N/A"
        n_sig = auto_roi_meta.get('n_sigma') or fallback_n_sigma or 2.0
        roi_bounds = auto_roi_meta.get('xrf_roi', ())
        bounds_str = f"{roi_bounds[0]:.1f}-{roi_bounds[1]:.1f} eV" if len(roi_bounds) == 2 else "N/A"
        fit_ok = fit_d.get('fit_success', False)

        return [
            "# Auto Element ROI: Active",
            f"# Auto Element: {elem} ({edge}-edge)",
            f"# Theoretical Emission Energy: {th_str}",
            f"# Fitted Peak Center: {pk_str} (Calibration Offset: {off_str})",
            f"# Fitted Resolution: FWHM={fwhm_str} (sigma={sig_str})",
            f"# Auto ROI Integration Limits (+/- {n_sig:.1f} sigma): {bounds_str}",
            f"# Auto Fit Status: {'Converged (Gaussian)' if fit_ok else 'Fallback (' + fit_d.get('fit_method', 'unknown') + ')'}",
        ]
    elif fallback_element:
        edge_str = f" ({fallback_edge}-edge)" if fallback_edge else ""
        return [
            "# Auto Element ROI: Disabled (Manual Selection)",
            f"# Detected Element: {fallback_element}{edge_str}",
        ]
    else:
        return [
            "# Auto Element ROI: Disabled (Manual Selection)",
        ]

def get_dynamic_mask(cx, cy, xt, yt, roi=None, poly=None):
    if cx is None or cy is None or len(cx) == 0 or len(cy) == 0:
        return np.array([], dtype=bool)
    xmin, xmax, ymin, ymax = np.min(cx), np.max(cx), np.min(cy), np.max(cy)
    mask = (cx >= xmin + xt) & (cx <= xmax - xt) & (cy >= ymin + yt) & (cy <= ymax - yt)
    if poly is not None and len(poly) > 2:
        path = Path(poly)
        points = np.column_stack((cx, cy))
        mask &= path.contains_points(points)
    elif roi:
        x1, x2 = sorted(roi[0:2]); y1, y2 = sorted(roi[2:4])
        mask &= (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    return mask

def _present_sum_and_count(values, axis):
    valid = np.isfinite(values)
    return np.sum(np.where(valid, values, 0), axis=axis), np.sum(valid, axis=axis)


def _present_mean(values, axis):
    total, count = _present_sum_and_count(values, axis)
    return np.divide(total, count, out=np.full(np.shape(total), np.nan, dtype=float), where=count > 0)


def _average_map(context, name, num_energies):
    sums = context['avg_maps'].get(name)
    if sums is None:
        return np.full(context['x_coords'].size, np.nan, dtype=float)
    counts = context.get('avg_map_counts', {}).get(name)
    if counts is None:
        return sums / max(num_energies, 1)
    return np.divide(sums, counts, out=np.full(np.shape(sums), np.nan, dtype=float), where=counts > 0)


def _legacy_grid_scatter_marker(path_pack, x, y):
    """Match scatter marker proportions to a regularly spaced legacy grid."""
    if not path_pack.get('legacy_gridded'):
        return 's', 1.0
    axes = [np.unique(axis) for axis in (x, y)]
    if any(axis.size < 2 for axis in axes):
        return 's', 1.0
    steps = [np.diff(axis) for axis in axes]
    if any(not np.allclose(step, step[0], rtol=1e-4, atol=1e-10) for step in steps):
        return 's', 1.0
    dx, dy = (float(step[0]) for step in steps)
    longest = max(dx, dy)
    width, height = dx / longest, dy / longest
    marker = Path([(-width, -height), (width, -height), (width, height),
                   (-width, height), (-width, -height)])
    return marker, longest / min(dx, dy)


def _plot_legacy_grid_image(ax, path_pack, x, y, values, cmap, norm=None):
    if not path_pack.get('legacy_gridded'):
        return None
    nx, ny = len(np.unique(x)), len(np.unique(y))
    if nx < 2 or ny < 2 or nx * ny != len(values):
        raise ValueError("Legacy image coordinates must form a complete two-dimensional grid")
    grid_x, grid_y = x.reshape(nx, ny), y.reshape(nx, ny)
    if not (np.all(grid_x == grid_x[:, :1]) and np.all(grid_y == grid_y[:1, :])):
        raise ValueError("Legacy image coordinates are not in recorded grid order")
    return ax.imshow(
        values.reshape(nx, ny).T, origin='lower',
        extent=[grid_x[0, 0], grid_x[-1, 0], grid_y[0, 0], grid_y[0, -1]],
        cmap=cmap, norm=norm, aspect='equal', interpolation='antialiased',
    )


def _set_map_array(artist, values):
    if isinstance(artist, AxesImage):
        ny, nx = artist.get_array().shape
        artist.set_data(values.reshape(nx, ny).T)
    else:
        artist.set_array(values)


def compute_optimal_scatter_size(ax, x, y, view_xlim=None, view_ylim=None, point_scale=1.0):
    """
    Computes the optimal Matplotlib scatter marker area `s` (in points^2) so that
    each square marker ('s') matches one physical scan pixel on `ax`.
    Prevents oversized default markers (s=36 pt^2) from overlapping across pixels
    in high-resolution bidirectional (serpentine) scans, which otherwise causes
    shifted ghost/shadow duplicates between even (L->R) and odd (R->L) scan rows.
    point_scale multiplies the square's side length after automatic sizing.
    """
    try:
        if x is None or y is None or len(x) < 2 or len(y) < 2:
            return 4.0 * point_scale ** 2

        dx_arr = np.abs(np.diff(x))
        valid_dx = dx_arr[dx_arr > 1e-5]
        step_x = float(np.median(valid_dx)) if valid_dx.size > 0 else 0.0

        dy_arr = np.abs(np.diff(y))
        valid_dy = dy_arr[dy_arr > 1e-5]
        step_y = float(np.median(valid_dy)) if valid_dy.size > 0 else 0.0

        if step_x <= 0.0 and step_y <= 0.0:
            return 4.0 * point_scale ** 2
        step_x = step_x if step_x > 0.0 else step_y
        step_y = step_y if step_y > 0.0 else step_x
        step = min(step_x, step_y)

        if view_xlim is not None and view_ylim is not None:
            x_span = abs(view_xlim[1] - view_xlim[0]) + step_x
            y_span = abs(view_ylim[1] - view_ylim[0]) + step_y
        else:
            x_span = float(np.max(x) - np.min(x)) + step_x
            y_span = float(np.max(y) - np.min(y)) + step_y

        fig = ax.figure
        bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        w_pt = max(float(bbox.width) * 72.0, 10.0)
        h_pt = max(float(bbox.height) * 72.0, 10.0)

        pt_per_mm = min(w_pt / max(x_span, step_x), h_pt / max(y_span, step_y))
        side_pt = step * pt_per_mm * 1.02
        return float(np.clip(side_pt ** 2, 0.04, 36.0) * point_scale ** 2)
    except Exception:
        return 1.0 * point_scale ** 2

def attach_dynamic_scatter_resizer(ax, scatter_artist, x, y, point_scale_getter=None):
    """
    Updates the scatter marker size dynamically when the user zooms or pans the map axis.
    """
    state = {'updating': False}
    def _on_lims_change(_ax):
        if state['updating']:
            return
        state['updating'] = True
        try:
            point_scale = point_scale_getter() if point_scale_getter is not None else 1.0
            new_s = compute_optimal_scatter_size(
                ax, x, y, view_xlim=ax.get_xlim(), view_ylim=ax.get_ylim(),
                point_scale=point_scale
            )
            scatter_artist.set_sizes([new_s])
        finally:
            state['updating'] = False
    ax.callbacks.connect('xlim_changed', _on_lims_change)
    ax.callbacks.connect('ylim_changed', _on_lims_change)
    return _on_lims_change

def generate_gaussian_psf(fwhm_x, fwhm_y, shape=(15, 15)):
    """Generates a normalized 2D Gaussian PSF."""
    sigma_x = fwhm_x / 2.355
    sigma_y = fwhm_y / 2.355
    y, x = np.mgrid[-shape[0]//2 + 1 : shape[0]//2 + 1,
                    -shape[1]//2 + 1 : shape[1]//2 + 1]
    psf = np.exp(-((x**2)/(2*sigma_x**2) + (y**2)/(2*sigma_y**2)))
    return psf / np.sum(psf)

def safe_richardson_lucy(image, psf, num_iter=20, eps=1e-12):
    """
    A stable Richardson-Lucy deconvolution implementation.
    Uses an epsilon to prevent division by zero in zero-valued/masked areas.
    """
    im_deconv = np.copy(image)
    psf_mirror = np.flip(psf)
    
    for _ in range(num_iter):
        blur = convolve2d(im_deconv, psf, mode='same', boundary='symm')
        ratio = image / (blur + eps)
        correction = convolve2d(ratio, psf_mirror, mode='same', boundary='symm')
        im_deconv *= correction
        im_deconv = np.nan_to_num(im_deconv, nan=0.0)
        im_deconv[im_deconv < 0] = 0.0
        
    return im_deconv

def apply_deconvolution_to_map(x, y, z, fwhm_um, num_iter=20, deconv_type='lucy', resolution=100):
    """
    Applies deconvolution to unstructured (x, y, z) data by gridding,
    deblurring, and interpolating back to the original scattered points.
    """
    if not HAS_SKIMAGE:
        print("[Warning] Deconvolution skipped: scikit-image is not installed.")
        return z
        
    if len(z) == 0:
        return z

    # 1. Define grid limits in mm
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    
    x_range = x_max - x_min
    y_range = y_max - y_min
    
    if x_range == 0 or y_range == 0:
        return z # Cannot grid a 1D line or point map
        
    xi = np.linspace(x_min, x_max, resolution)
    yi = np.linspace(y_min, y_max, resolution)
    grid_x, grid_y = np.meshgrid(xi, yi)
    
    # 2. Grid the unstructured data (linear interpolation)
    grid_z = griddata((x, y), z, (grid_x, grid_y), method='linear')
    grid_z = np.nan_to_num(grid_z, nan=0.0)
    grid_z = np.clip(grid_z, 0.0, None)  # Enforce non-negativity
    
    z_max = np.max(grid_z)
    if z_max <= 0:
        return z  # All zeros, nothing to deconvolve
        
    # Normalize grid_z to [0, 1] range to prevent numerical overflow/underflow
    grid_z_norm = grid_z / z_max
    
    # 3. Calculate pixel spacing in mm
    dx = x_range / (resolution - 1)
    dy = y_range / (resolution - 1)
    
    # 4. Convert FWHM from micrometers to pixels (1 um = 0.001 mm)
    fwhm_x_px = (fwhm_um / 1000.0) / dx
    fwhm_y_px = (fwhm_um / 1000.0) / dy
    
    # Limit minimum FWHM to avoid zero division in PSF calculation
    fwhm_x_px = max(fwhm_x_px, 0.1)
    fwhm_y_px = max(fwhm_y_px, 0.1)
    
    # 5. Generate PSF
    k_size_x = int(np.ceil(fwhm_x_px * 3.5)) // 2 * 2 + 1
    k_size_y = int(np.ceil(fwhm_y_px * 3.5)) // 2 * 2 + 1
    k_size = max(k_size_x, k_size_y, 5)
    
    psf = generate_gaussian_psf(fwhm_x_px, fwhm_y_px, shape=(k_size, k_size))
    
    # 6. Run restoration
    deconvolved_grid = None
    try:
        if deconv_type == 'lucy':
            # Use our custom stable Richardson-Lucy implementation instead of skimage
            # to prevent NaN propagation on zero/masked regions.
            deconvolved_grid = safe_richardson_lucy(grid_z_norm, psf, num_iter=num_iter)
        else:
            # Wiener filter is frequency-domain, so run it safely and clip negative artifacts
            deconvolved_grid, _ = restoration.unsupervised_wiener(grid_z_norm, psf)
            deconvolved_grid = np.nan_to_num(deconvolved_grid, nan=0.0)
            deconvolved_grid = np.clip(deconvolved_grid, 0.0, None)
    except Exception as e:
        print(f"[Deconv Error] restoration failed: {e}. Falling back to input.")
        return z
        
    if deconvolved_grid is None:
        return z
        
    # Scale back to original intensity range
    deconvolved_grid = deconvolved_grid * z_max
    
    # 7. Interpolate the deconvolved grid back to the original scattered coordinates
    try:
        rgi = RegularGridInterpolator((yi, xi), deconvolved_grid, bounds_error=False, fill_value=0.0)
        z_deconv = rgi(np.column_stack((y, x)))
        # Replace any residual NaNs with 0.0
        z_deconv = np.nan_to_num(z_deconv, nan=0.0)
        return z_deconv
    except Exception as e:
        print(f"[Interpolation Error] Failed to map back to scattered: {e}")
        return z

# --- Core Dashboard State & Synchronization ---

class Synchronizer:
    def __init__(self, all_energies, representative_energy, map_roi=None, use_color=True, use_full_metadata=False, calibrated_energies=None, channel_roi=(0, 255), xrf_roi=None, auto_element_roi=False, element=None, edge=None, n_sigma=2.0):
        self.all_energies = all_energies
        self.calibrated_energies = calibrated_energies if calibrated_energies is not None else all_energies
        self.energy_idx = self._find_nearest_idx(representative_energy)
        self.map_roi = map_roi
        self.use_color = use_color
        self.use_full_metadata = use_full_metadata
        self.dashboards = []
        self.summary_dash = None
        self.is_syncing = False
        self.channel_roi = channel_roi
        self.xrf_roi = xrf_roi
        self.auto_element_roi = auto_element_roi
        self.detected_element = element
        self.detected_edge = edge
        self.n_sigma = n_sigma
        self.auto_element_roi_info = None
        self.auto_roi_label = None
        self.element_fit_preview = None
        self.element_fit_previews = None
        self.contrast_percentiles = (0.0, 100.0)
        self.point_size_scale = 1.0
        self.use_log = False 
        self.use_log_spec = False # New: Log scale for spectra
        self.hist_scope = 'full' # 'full', 'roi', or 'both'
        self.current_roi = map_roi
        self.current_poly = []
        self.mode = 'rect'
        self.full_metadata = use_full_metadata
        self.status_widget = None
        self.user_metadata = None
        self.i0_calib_enabled = False
        self.i0_energy_shift = 0.0
        self.ipfy_mode = False
        # SDD Energy Calibration
        self.sdd_calib_data = sdd_calib.load_calibration()
        self.use_sdd_calib = True if (xrf_roi is not None and self.sdd_calib_data) else False
        
        # Initialize energy_roi dynamically based on xrf_roi or first detector calibration and channel_roi
        if xrf_roi is not None:
            self.energy_roi = (float(min(xrf_roi)), float(max(xrf_roi)))
        else:
            self.energy_roi = (1470.0, 1500.0) # Fallback
            if self.sdd_calib_data:
                first_det = next(iter(self.sdd_calib_data.keys()), None)
                if first_det:
                    gain = self.sdd_calib_data[first_det].get('gain', 1.0)
                    offset = self.sdd_calib_data[first_det].get('offset', 0.0)
                    e1 = sdd_calib.channel_to_energy(self.channel_roi[0], gain, offset)
                    e2 = sdd_calib.channel_to_energy(self.channel_roi[1], gain, offset)
                    self.energy_roi = (float(min(e1, e2)), float(max(e1, e2)))
                
        # Deconvolution Settings
        self.use_deconv = False
        self.deconv_type = 'lucy'
        self.deconv_fwhm_um = 10.0
        self.deconv_iterations = 20
        # SDD Selection for Averaging
        self.selected_detectors = None

    def broadcast_selected_detectors(self, selected_list):
        """Updates the list of SDDs included in the Selected Average."""
        self.selected_detectors = list(selected_list)
        sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
        if sd and 'path_pack' in sd.ctx:
            sd.ctx['path_pack']['selected_detectors'] = list(selected_list)
        print(f"  [SDD Selection] Active for selected average: {self.selected_detectors}")
        if sd:
            sd.update_plots(self.current_roi, self.current_poly, self.mode)

    def _find_nearest_idx(self, value):
        if value is None or len(self.all_energies) == 0: return 0
        return np.argmin(np.abs(self.all_energies - value))

    def update_energy_sliders(self, new_idx):
        if getattr(self, '_updating_sliders', False): return
        self._updating_sliders = True
        try:
            val = int(new_idx)
            for s in getattr(self, 'energy_sliders', []):
                if s.value != val:
                    s.value = val
            for l in getattr(self, 'energy_labels', []):
                l.description = f"{self.calibrated_energies[val]:.2f} eV"
        finally:
            self._updating_sliders = False

    def broadcast_energy(self, new_idx):
        if self.is_syncing: return
        self.is_syncing = True
        try:
            self.energy_idx = int(new_idx)
            self.update_energy_sliders(self.energy_idx)
            print(f"  [Energy Select] Switching all plots to {self.calibrated_energies[self.energy_idx]:.2f} eV...")
            for d in self.dashboards:
                try:
                    d.update_energy(self.energy_idx)
                except Exception as e:
                    print(f"    ! Error updating {d.name} energy: {e}")
            print("  [Energy Select] Update complete.")
        finally:
            self.is_syncing = False

    def broadcast_i0_calib(self, enabled=None, shift=None):
        """Updates I0 energy calibration settings and refreshes normalized plots."""
        if enabled is not None: self.i0_calib_enabled = enabled
        if shift is not None: self.i0_energy_shift = shift
        
        # Propagate to path_pack for other modules
        sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
        if sd:
            sd.ctx['path_pack']['i0_calib_enabled'] = self.i0_calib_enabled
            sd.ctx['path_pack']['i0_energy_shift'] = self.i0_energy_shift
            
            # Recalculate ext_i0_values if it's an external I0
            if sd.ctx.get('ext_i0_df') is not None:
                df = sd.ctx['ext_i0_df']
                e_col, i_col = sd.ctx['ext_i0_cols']
                x = df[e_col].values
                y = df[i_col].values
                # Apply smoothing if it was enabled (simplified for now, using stored y_preview if available)
                # Actually, better to just use the x_sorted, y_sorted we stored
                if sd.ctx.get('ext_i0_raw_xy') is not None:
                    x_s, y_s = sd.ctx['ext_i0_raw_xy']
                    x_shifted = x_s + (self.i0_energy_shift if self.i0_calib_enabled else 0.0)
                    sd.ctx['ext_i0_values'] = np.interp(sd.ctx['calibrated_energies'], x_shifted, y_s)
        
        print(f"  [I0 Energy Calib] Enabled: {self.i0_calib_enabled}, Shift: {self.i0_energy_shift}")
        if sd:
            sd.update_plots(self.current_roi, self.current_poly, self.mode)
        
    def broadcast_deconv(self, use_deconv=None, deconv_type=None, deconv_fwhm_um=None, deconv_iterations=None):
        """Updates deconvolution settings and forces map updates."""
        if use_deconv is not None: self.use_deconv = use_deconv
        if deconv_type is not None: self.deconv_type = deconv_type
        if deconv_fwhm_um is not None: self.deconv_fwhm_um = deconv_fwhm_um
        if deconv_iterations is not None: self.deconv_iterations = deconv_iterations
        
        print(f"  [Deconv Update] Enabled: {self.use_deconv}, Type: {self.deconv_type}, FWHM: {self.deconv_fwhm_um} um, Iter: {self.deconv_iterations}")
        
        for d in self.dashboards:
            try:
                d.update_energy(self.energy_idx)
            except Exception as e:
                print(f"    ! Error refreshing map for {d.name}: {e}")
        
    def broadcast_theme(self):
        self.use_color = not self.use_color
        for d in self.dashboards:
            d.update_theme(self.use_color)

    def broadcast(self, source, roi_or_poly, mode='rect'):
        if self.is_syncing: return
        self.is_syncing = True
        try:
            self.current_roi = roi_or_poly if mode == 'rect' else self.current_roi
            self.current_poly = roi_or_poly if mode == 'poly' else self.current_poly
            self.mode = mode
            
            # Use global registry if local ref is missing
            sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
            
            for d in self.dashboards:
                d.current_roi = self.current_roi
                d.current_poly = self.current_poly
                d.sync_to_mode() # Ensure active selector matches mode

                # Update visual markers on map
                if mode == 'rect':
                    x1, x2, y1, y2 = self.current_roi
                    d.rect_patch.set_xy((x1, y1))
                    d.rect_patch.set_width(x2 - x1)
                    d.rect_patch.set_height(y2 - y1)
                    d.rect_patch.set_visible(True)
                    d.poly_line.set_visible(False)
                    # Sync the interactive selector if it's not the source
                    if d != source and hasattr(d, 'selector_rect'):
                        try: d.selector_rect.extents = (x1, x2, y1, y2)
                        except: pass
                else:
                    if len(self.current_poly) > 0:
                        d.poly_line.set_data([v[0] for v in self.current_poly], [v[1] for v in self.current_poly])
                        d.poly_line.set_visible(True)
                    d.rect_patch.set_visible(False)
                    if d != source and hasattr(d, 'selector_poly'):
                        try: d.selector_poly.verts = self.current_poly
                        except: pass
                
                d.update_spectrum()
            
            if sd: 
                print(f"  [Map Broadcast] Updating summary plots (Mode: {mode})...", flush=True)
                sd.update_plots(self.current_roi, self.current_poly, self.mode)
        except Exception as e:
            print(f"  [Broadcast Error] {e}", flush=True)
            import traceback; traceback.print_exc()
        finally:
            for d in self.dashboards: d.fig.canvas.draw_idle()
            if self.summary_dash: self.summary_dash.fig.canvas.draw_idle()
            self.is_syncing = False

    def clear_element_fit(self):
        if self.auto_element_roi_info is None:
            return
        self.auto_element_roi_info = None
        self.element_fit_preview = None
        self.element_fit_previews = None
        if self.auto_roi_label:
            self.auto_roi_label.value = "Manual ROI selected; fit again to update."
        if hasattr(self, 'element_fit_image'):
            self.element_fit_image.layout.display = 'none'
        contexts = [d.ctx for d in self.dashboards]
        if self.summary_dash:
            contexts.append(self.summary_dash.ctx)
        for context in contexts:
            context.get('path_pack', {}).pop('auto_element_roi_info', None)

    def broadcast_channel_roi(self, source, new_roi):
        if self.is_syncing: return
        self.is_syncing = True
        try:
            self.clear_element_fit()
            x1, x2 = new_roi
            self.channel_roi = new_roi
            
            # 1. Update the status widget
            if self.status_widget:
                self.status_widget.value = f"Spectral ROI: {x1*10.0:.1f}-{x2*10.0:.1f} eV (Ch{x1}-{x2}). (Energy Map updated. Click REFRESH for Average Map & Summary)"
            
            # Update numeric input widgets if available
            if hasattr(self, 'roi_start_widget') and self.roi_start_widget:
                rounded_x1 = round(x1 * 10.0, 2)
                if abs(self.roi_start_widget.value - rounded_x1) > 0.01:
                    self.roi_start_widget.value = rounded_x1
            if hasattr(self, 'roi_end_widget') and self.roi_end_widget:
                rounded_x2 = round(x2 * 10.0, 2)
                if abs(self.roi_end_widget.value - rounded_x2) > 0.01:
                    self.roi_end_widget.value = rounded_x2
            
            print(f"[DASHBOARD] Broadcasting new ROI: {new_roi}")
            
            # 2. Update the master context
            sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
            if sd: sd.ctx['channel_roi'] = new_roi
            for d in self.dashboards: d.ctx['channel_roi'] = new_roi
            # Sync back to path_pack so exports see the updated ROI
            for d in self.dashboards:
                if 'path_pack' in d.ctx:
                    d.ctx['path_pack']['channel_roi'] = new_roi
 
            # 3. Synchronize ALL selectors and update map images for the current energy
            for d in self.dashboards:
                # Update the SpanSelector extents
                if d != source and hasattr(d, 'selector_span') and d.selector_span:
                    curr_ext = d.selector_span.extents
                    if abs(curr_ext[0] - x1 * 10.0) > 1.0 or abs(curr_ext[1] - x2 * 10.0) > 1.0:
                        try: d.selector_span.extents = (x1 * 10.0, x2 * 10.0)
                        except: pass
                
                # Re-draw the maps using the new integrated intensities
                try:
                    d.update_energy(self.energy_idx)
                except Exception as e:
                    print(f"    ! Error refreshing map for {d.name}: {e}")

            print(f"  [Channel Sync] Map ROI updated to Ch{x1}-{x2} for all detectors.", flush=True)
        except Exception as e:
            print(f"  [Channel Sync Error] {e}")
            import traceback; traceback.print_exc()
        finally:
            for d in self.dashboards: d.fig.canvas.draw_idle()
            self.is_syncing = False

    def broadcast_energy_roi(self, source, new_roi):
        """Synchronizes ROIs based on physical Energy (eV)."""
        if self.is_syncing: return
        self.is_syncing = True
        try:
            e1, e2 = new_roi
            fit_roi = self.auto_element_roi_info.get('xrf_roi') if self.auto_element_roi_info else None
            if fit_roi is not None and not np.allclose(new_roi, fit_roi, rtol=0, atol=0.01):
                self.clear_element_fit()
            self.energy_roi = new_roi
            
            if self.status_widget:
                self.status_widget.value = f"Energy ROI: {e1:.1f}-{e2:.1f} eV. (Click REFRESH for Average Map & Summary)"
            
            # Update numeric input widgets if available
            if hasattr(self, 'roi_start_widget') and self.roi_start_widget:
                rounded_e1 = round(e1, 2)
                if abs(self.roi_start_widget.value - rounded_e1) > 0.01:
                    self.roi_start_widget.value = rounded_e1
            if hasattr(self, 'roi_end_widget') and self.roi_end_widget:
                rounded_e2 = round(e2, 2)
                if abs(self.roi_end_widget.value - rounded_e2) > 0.01:
                    self.roi_end_widget.value = rounded_e2

            print(f"[DASHBOARD] Broadcasting Energy ROI: {new_roi}")
            
            sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
            if sd: sd.ctx['energy_roi'] = new_roi

            for d in self.dashboards:
                if d != source and hasattr(d, 'selector_span') and d.selector_span:
                    try: d.selector_span.extents = (e1, e2)
                    except: pass
                
                # Update map images (each detector will calculate its own channel bounds)
                try:
                    d.update_energy(self.energy_idx)
                except Exception as e:
                    print(f"    ! Error refreshing map for {d.name}: {e}")

        except Exception as e:
            print(f"  [Energy ROI Sync Error] {e}")
        finally:
            for d in self.dashboards: d.fig.canvas.draw_idle()
            self.is_syncing = False

    def refit_element_roi(self, element_override=None, edge_override=None, n_sigma=None, fit_source='combined'):
        """
        Re-fits Gaussian peak to the element's emission line using the currently selected pixels
        (or active image) and updates the synchronized energy ROI across all detectors and UI widgets.
        """
        self.element_fit_previews = None
        elem = element_override or self.detected_element
        edge = edge_override if element_override else self.detected_edge
        if elem:
            parsed_elem, parsed_edge = elem_roi_utils.extract_element_and_edge(elem)
            if parsed_elem:
                elem, edge = parsed_elem, edge or parsed_edge
        
        # If element is not set, try to extract from scan_name or sample_name
        if not elem:
            sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
            if sd and 'path_pack' in sd.ctx:
                elem, edge = elem_roi_utils.infer_scan_element_and_edge(sd.ctx['path_pack'])
                            
        if not elem:
            try:
                root = get_tk_root()
                user_in = safe_simpledialog_askstring("Element ROI", "Enter element symbol (e.g. Si, Fe, O, Si-K):", parent=root)
                if user_in:
                    e, ed = elem_roi_utils.extract_element_and_edge(user_in)
                    if e:
                        elem, edge = e, ed
            except Exception:
                pass

        if not elem:
            print("  [Auto-ROI Warning] Could not determine element. Please specify an element (e.g. 'Si').")
            if self.status_widget:
                self.status_widget.value = "[Auto-ROI Warning] Could not determine element."
            return None
            
        th_energy = elem_roi_utils.get_theoretical_emission_energy(elem, edge)
        if th_energy is None:
            print(f"  [Auto-ROI Warning] No emission line found for element: {elem}-{edge}")
            if self.status_widget:
                self.status_widget.value = f"[Auto-ROI Warning] No emission line for {elem}-{edge}."
            return None
            
        fit_sigma = self.n_sigma if n_sigma is None else n_sigma
        if not np.isfinite(fit_sigma) or fit_sigma <= 0:
            print("  [Auto-ROI Warning] The ROI width must be a positive, finite number of sigma.")
            if self.status_widget:
                self.status_widget.value = "[Auto-ROI Warning] ROI width must be positive and finite."
            return None

        sdd_rows = [d for d in self.dashboards if not d.is_mcc]
        if fit_source != 'combined' and fit_source not in [d.name for d in sdd_rows]:
            message = f"Selected fit detector {fit_source} has no spectrum at this energy."
            print(f"  [Auto-ROI Warning] {message}")
            if self.status_widget:
                self.status_widget.value = f"[Auto-ROI Warning] {message}"
            return None
        for d in sdd_rows:
            try:
                calibration = self.sdd_calib_data[d.name]
                gain, offset = float(calibration['gain']), float(calibration['offset'])
                valid = np.isfinite(gain) and gain > 0 and np.isfinite(offset) and (gain != 1.0 or offset != 0.0)
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                message = f"Missing or invalid XRF calibration for {d.name}; run SDD calibration first."
                print(f"  [Auto-ROI Warning] {message}")
                if self.status_widget:
                    self.status_widget.value = f"[Auto-ROI Warning] {message}"
                return None
            
        # Collect calibrated spectra for the currently active mask
        e_grid = np.arange(max(0, th_energy - 100), th_energy + 100, 1.0)
        combined_counts = np.zeros_like(e_grid, dtype=float)
        detectors_used = 0
        spectra = {}
        
        for d in sdd_rows:
            if getattr(d, 's2d_rep', None) is None:
                spectra[d.name] = None
                continue
            m = get_dynamic_mask(
                d.ctx['x_coords'][:len(d.s2d_rep)], 
                d.ctx['y_coords'][:len(d.s2d_rep)], 
                d.ctx['x_trim'], 
                d.ctx['y_trim'], 
                roi=self.current_roi, 
                poly=self.current_poly if self.mode == 'poly' else None
            )
            if not np.any(m):
                spectra[d.name] = None
                continue
            spec, count = _present_sum_and_count(d.s2d_rep[m], axis=0)
            if not np.any(count):
                spectra[d.name] = None
                continue
            
            gain = self.sdd_calib_data[d.name].get('gain', 1.0)
            offset = self.sdd_calib_data[d.name].get('offset', 0.0)
            e_axis_det = sdd_calib.channel_to_energy(np.arange(256), gain, offset)
            
            interp_counts = np.interp(e_grid, e_axis_det, spec, left=0.0, right=0.0)
            spectra[d.name] = interp_counts
            combined_counts += interp_counts
            detectors_used += 1

        spectra = {'combined': combined_counts if detectors_used else None, **spectra}
        previews = {}
        for source, counts in spectra.items():
            if counts is None or np.max(counts) <= 0:
                previews[source] = {'counts': counts, 'fit': None, 'error': 'Insufficient counts'}
                continue
            fit = elem_roi_utils.fit_gaussian_xrf_roi(
                e_grid, counts, th_energy, search_half_window_ev=40.0, n_sigma=fit_sigma)
            previews[source] = {
                'counts': counts, 'fit': fit,
                'error': None if fit['fit_success'] else fit.get('failure_reason', 'fit did not converge')
            }
        self.element_fit_previews = {'energy': e_grid, 'theory': th_energy, 'sources': previews}
        selected = previews[fit_source]
        fit_res = selected['fit']
        if selected['error']:
            message = f"Gaussian fit failed for {elem}-{edge} ({fit_source}): {selected['error']}. ROI unchanged."
            print(f"  [Auto-ROI Warning] {message}")
            if self.status_widget:
                self.status_widget.value = f"[Auto-ROI Warning] {message}"
            return None
        roi_min = fit_res['roi_min_ev']
        roi_max = fit_res['roi_max_ev']
        self.detected_element, self.detected_edge = elem, edge
        self.n_sigma = fit_sigma
        self.element_fit_preview = (e_grid, selected['counts'], fit_res, th_energy)
        
        # Save structured auto element ROI metadata
        auto_info = {
            'element': elem,
            'edge': edge,
            'theoretical_ev': th_energy,
            'xrf_roi': (roi_min, roi_max),
            'fit_details': fit_res,
            'fit_source': fit_source,
            'n_sigma': self.n_sigma
        }
        self.auto_element_roi_info = auto_info
        sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
        if sd and hasattr(sd, 'ctx') and 'path_pack' in sd.ctx:
            sd.ctx['path_pack']['auto_element_roi_info'] = auto_info
        for d in self.dashboards:
            if hasattr(d, 'ctx') and 'path_pack' in d.ctx:
                d.ctx['path_pack']['auto_element_roi_info'] = auto_info
        
        # Enable SDD energy calibration and broadcast new ROI
        self.use_sdd_calib = True
        self.broadcast_energy_roi(None, (roi_min, roi_max))
        
        shift = fit_res['peak_center_ev'] - th_energy
        print(f"  [Auto Element ROI] Re-fitted {elem} ({edge}-edge), source: {fit_source}:")
        print(f"    Peak center: {fit_res['peak_center_ev']:.1f} eV (Theory: {th_energy:.1f} eV, Offset: {shift:+.1f} eV)")
        print(f"    Resolution: FWHM = {fit_res['fwhm_ev']:.1f} eV (sigma = {fit_res['sigma_ev']:.1f} eV)")
        print(f"    Applied ROI (+/- {self.n_sigma:.1f} sigma): {roi_min:.1f} - {roi_max:.1f} eV")
        
        if self.auto_roi_label:
            self.auto_roi_label.value = f"{fit_source}: {elem} peak {fit_res['peak_center_ev']:.1f} eV (FWHM: {fit_res['fwhm_ev']:.1f} eV)"
        if self.status_widget:
            self.status_widget.value = f"[Auto-ROI] {elem}: {roi_min:.1f}-{roi_max:.1f} eV. Click REFRESH for Summary."
            
        return fit_res

    def broadcast_contrast(self, new_percentiles):
        """Updates contrast limits for all map plots based on percentiles."""
        self.contrast_percentiles = new_percentiles
        for d in self.dashboards:
            d.update_contrast()
        for d in self.dashboards:
            d.fig.canvas.draw_idle()

    def broadcast_point_size(self, point_scale):
        self.point_size_scale = point_scale
        for d in self.dashboards:
            d.update_point_size()
            d.fig.canvas.draw_idle()

    def broadcast_log(self, use_log):
        """Toggles log scale for all map plots."""
        self.use_log = use_log
        for d in self.dashboards:
            d.update_contrast() # Contrast update also handles norm update
        for d in self.dashboards:
            d.fig.canvas.draw_idle()

    def broadcast_log_spec(self, use_log):
        """Toggles log scale for all spectral plots."""
        self.use_log_spec = use_log
        for d in self.dashboards:
            d.update_spectrum()
            if not d.is_mcc:
                d.update_histogram()
        for d in self.dashboards:
            d.fig.canvas.draw_idle()

    def broadcast_hist_scope(self, new_scope):
        """Updates histogram scope ('full', 'roi', or 'both') across all rows."""
        self.hist_scope = new_scope
        for d in self.dashboards:
            d.update_histogram()
        for d in self.dashboards:
            d.fig.canvas.draw_idle()

    def force_global_refresh(self, btn=None):
        """Forces a full re-calculation using the current master state."""
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        if self.is_syncing: return
        
        if self.use_sdd_calib:
            current_roi = self.energy_roi
            roi_type = "Energy"
            roi_label = f"{current_roi[0]:.1f}-{current_roi[1]:.1f} eV"
        else:
            current_roi = self.channel_roi
            roi_type = "Channel"
            roi_label = f"Ch{current_roi[0]}-{current_roi[1]}"
            
        sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
        refresh_ctx = sd.ctx if sd else self.dashboards[0].ctx
        if (getattr(self, '_last_refresh_roi', None) == (current_roi, self.use_sdd_calib)
                and refresh_ctx.get('_average_map_roi') == _image_roi_state(self, refresh_ctx)):
            import datetime
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"\n[{timestamp}] [GLOBAL REFRESH] Spectral {roi_type} ROI {roi_label} has not changed. Skipping redundant I/O.", flush=True)
            if self.status_widget:
                self.status_widget.value = f"[{timestamp}] REFRESH SKIPPED (ROI Unchanged)."
            return
            
        self.is_syncing = True 
        try:
            import datetime
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"\n[{timestamp}] [GLOBAL REFRESH] Re-integrating stack for {roi_type} ROI {roi_label}...", flush=True)
            if self.status_widget:
                self.status_widget.value = f"[{timestamp}] RE-INTEGRATING STACK... (Please wait)"
            
            sd = self.summary_dash or _GLOBAL_SUMMARY_DASH
            master_ctx = sd.ctx if sd else self.dashboards[0].ctx
            master_ctx['_average_map_roi'] = None
            
            # 1. Re-calculate the 4D stack from binary files
            path_pack = master_ctx['path_pack']
            all_energies = self.all_energies
            det_names = master_ctx['detector_names']
            num_pixels = master_ctx['x_coords'].size
            roll_shift = master_ctx.get('roll_shift', 0)
            
            for det in det_names:
                master_ctx['stack_maps'][det].fill(np.nan)
                
                # Determine channel bounds for this detector
                if self.use_sdd_calib:
                    e_min, e_max = self.energy_roi
                    ch1, ch2 = sdd_calib.get_calibrated_bounds(e_min, e_max, det, self.sdd_calib_data)
                    ch_slice = slice(ch1, ch2)
                else:
                    ch1, ch2 = self.channel_roi
                    ch_slice = slice(ch1, ch2 + 1)
                
                for e_idx, energy in enumerate(all_energies):
                    p = path_pack['sdd_files'][det].get(energy)
                    if p and sdd_source_exists(p):
                        try:
                            s2d = read_sdd_source(p)[:num_pixels]
                            num_s = len(s2d)
                            if roll_shift != 0: s2d = np.roll(s2d, shift=roll_shift, axis=0)
                            inten = np.sum(s2d[:, ch_slice], axis=1)
                            master_ctx['stack_maps'][det][e_idx, :num_s] = inten
                        except Exception as e:
                            print(f"  [Error] Failed to refresh {det} at {energy} eV: {e}")
                sums, counts = _present_sum_and_count(master_ctx['stack_maps'][det], axis=0)
                master_ctx['avg_maps'][det] = sums
                master_ctx['avg_map_counts'][det] = counts

            master_ctx['_average_map_roi'] = _image_roi_state(self, master_ctx)
            self._last_refresh_roi = (current_roi, self.use_sdd_calib)

            # 2. Update all row dashboards with the new context
            for d in self.dashboards:
                d.ctx = master_ctx
                # Re-draw map and spectrum
                d.update_energy(self.energy_idx)
            
            # 3. Update the existing Summary Dashboard (NO RE-CREATION)
            if sd:
                print("  -> Updating Summary plots...", flush=True)
                sd.ctx = master_ctx
                try:
                    sd.update_plots(self.current_roi, self.current_poly, self.mode, autoscale_y=True)
                except Exception as e:
                    print(f"  [Critical Summary Plot Error] {e}", flush=True)
            else:
                print("  [Warning] No Summary Dashboard found to refresh.", flush=True)

            if self.status_widget:
                self.status_widget.value = f"[{timestamp}] REFRESH COMPLETE: {roi_label}."
            print(f"[{timestamp}] [GLOBAL REFRESH] Complete.", flush=True)
        except Exception as e:
            print(f"  [Refresh Error] {e}", flush=True)
            import traceback; traceback.print_exc()
        finally:
            self.is_syncing = False
            for d in self.dashboards: d.fig.canvas.draw_idle()
            if sd: sd.fig.canvas.draw_idle()

def _image_roi_state(sync, context):
    return (sync.use_sdd_calib, tuple(sync.energy_roi if sync.use_sdd_calib else context['channel_roi']))


def _check_average_map_roi(sync, context):
    if context.get('_average_map_roi') != _image_roi_state(sync, context):
        raise ValueError("The stack average uses a different XRF ROI. Click Refresh Plots before saving images.")


def _image_export_base(scan_name, detector_name, sync, context):
    base = f"{scan_name}_{detector_name}"
    if not detector_name.startswith("mcc"):
        if sync.use_sdd_calib:
            low, high = sync.energy_roi
            roi = f"{float(low)}-{float(high)}eV"
        else:
            low, high = context['channel_roi']
            roi = f"Ch{low}-{high}"
        base += f"_ROI_{roi}"
    return base


def _image_export_names(scan_name, detector_name, energy, multi_energy, sync, context):
    base = _image_export_base(scan_name, detector_name, sync, context)
    names = [f"{base}_{energy:.2f}eV.png", f"{base}_{energy:.2f}eV.tiff"]
    if multi_energy:
        names.extend([f"{base}_StackAverage.png", f"{base}_StackAverage.tiff",
                      f"{base}_Histogram.png"])
    return names


def _image_export_path(directory, filename, suffix):
    if suffix is None:
        return get_safe_save_path(directory, filename)
    base, extension = os.path.splitext(filename)
    return os.path.join(directory, f"{base}{suffix}{extension}")


class DashboardRow:
    def __init__(self, name, sync_obj, context):
        self.name, self.sync = name, sync_obj
        self.ctx = context # dict containing all data arrays
        self.current_roi = self.sync.current_roi
        self.current_poly = self.sync.current_poly
        self.rep_e = sync_obj.all_energies[sync_obj.energy_idx]
        self.line_spec, self.rect_patch, self.poly_line, self.span_vspan = None, None, None, None
        self.sc_en, self.sc_avg = None, None
        self.scatter_size_updaters = []
        self.s2d_rep = None 
        self.is_mcc = name.startswith('mcc')
        self.selector_rect, self.selector_poly, self.selector_span = None, None, None

    def load_rep_data(self):
        if self.is_mcc:
            # MCC is just a single channel per pixel, stored in mcc_maps [energies, pixels]
            num_pts = self.ctx['x_coords'].size
            self.s2d_rep = self.ctx['mcc_maps'][self.name][self.sync.energy_idx, :num_pts]
            return

        p = self.ctx['path_pack']['sdd_files'][self.name].get(self.rep_e)
        if not p or not sdd_source_exists(p):
            self.s2d_rep = np.full((self.ctx['x_coords'].size, 256), np.nan)
            return
        try:
            data = read_sdd_source(p)[:self.ctx['x_coords'].size]
            num_s = len(data)
            if self.ctx['roll_shift'] != 0:
                data = np.roll(data, shift=self.ctx['roll_shift'], axis=0)
            if num_s == self.ctx['x_coords'].size:
                self.s2d_rep = data
            else:
                self.s2d_rep = np.full((self.ctx['x_coords'].size, 256), np.nan)
                self.s2d_rep[:num_s] = data
        except Exception as e:
            print(f"Error loading data for {self.name} at {self.rep_e} eV: {e}")
            self.s2d_rep = np.full((self.ctx['x_coords'].size, 256), np.nan)

    def update_contrast(self):
        """Re-calculates color limits and normalization (linear/log)."""
        if not self.sc_en: return
        from matplotlib.colors import LogNorm, Normalize
        
        # Energy Map
        data = self.sc_en.get_array()
        if data is not None:
            data = np.ma.asarray(data).compressed()
            data = data[np.isfinite(data)]
        if data is not None and len(data) > 0:
            vmin = np.nanpercentile(data, self.sync.contrast_percentiles[0])
            vmax = np.nanpercentile(data, self.sync.contrast_percentiles[1])
            if vmin == vmax: vmax = vmin + 1.0
            
            if self.sync.use_log:
                # Ensure vmin is positive for log scale
                vmin = max(vmin, np.nanmin(data[data > 0]) if np.any(data > 0) else 1.0)
                norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
            else:
                norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
            self.sc_en.set_norm(norm)
            
        # Average Map
        if self.sc_avg:
            data_avg = self.sc_avg.get_array()
            if data_avg is not None:
                data_avg = np.ma.asarray(data_avg).compressed()
                data_avg = data_avg[np.isfinite(data_avg)]
            if data_avg is not None and len(data_avg) > 0:
                vmin = np.nanpercentile(data_avg, self.sync.contrast_percentiles[0])
                vmax = np.nanpercentile(data_avg, self.sync.contrast_percentiles[1])
                if vmin == vmax: vmax = vmin + 1.0
                
                if self.sync.use_log:
                    vmin = max(vmin, np.nanmin(data_avg[data_avg > 0]) if np.any(data_avg > 0) else 1.0)
                    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
                else:
                    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
                self.sc_avg.set_norm(norm)

    def update_point_size(self):
        for update_size in self.scatter_size_updaters:
            update_size(None)

    def update_energy(self, new_idx):
        self.rep_e = self.sync.all_energies[new_idx]
        self.load_rep_data()
        if self.is_mcc:
            m_rep = self.s2d_rep # In MCC mode, s2d_rep is already the map for this energy
        else:
            if self.sync.use_sdd_calib:
                e1, e2 = self.sync.energy_roi
                ch1, ch2 = sdd_calib.get_calibrated_bounds(e1, e2, self.name, self.sync.sdd_calib_data)
                ch_slice = slice(ch1, ch2)
            else:
                ch1, ch2 = self.ctx['channel_roi']
                ch_slice = slice(ch1, ch2 + 1)
            m_rep = np.sum(self.s2d_rep[:, ch_slice], axis=1)
        tm = get_dynamic_mask(self.ctx['x_coords'][:len(m_rep)], self.ctx['y_coords'][:len(m_rep)], self.ctx['x_trim'], self.ctx['y_trim'])
        if self.sc_en:
            try:
                data = m_rep[tm]
                if self.sync.use_deconv and not self.is_mcc:
                    data = apply_deconvolution_to_map(
                        self.ctx['x_coords'][:len(m_rep)][tm],
                        self.ctx['y_coords'][:len(m_rep)][tm],
                        data,
                        self.sync.deconv_fwhm_um,
                        self.sync.deconv_iterations,
                        self.sync.deconv_type
                    )
                if len(data) == self.sc_en.get_array().size:
                    _set_map_array(self.sc_en, data)
                    # Apply contrast scaling
                    finite = data[np.isfinite(data)]
                    if finite.size:
                        vmin = np.percentile(finite, self.sync.contrast_percentiles[0])
                        vmax = np.percentile(finite, self.sync.contrast_percentiles[1])
                        if vmin == vmax: vmax = vmin + 1.0
                        self.sc_en.set_clim(vmin, vmax)
                
                det_id = int(self.name.replace('sdd','')) if 'sdd' in self.name else None
                title_name = (get_sdd_label(det_id, self.ctx) if det_id else 
                             (MCC_NAMES.get(int(self.name.replace('mcc','')), self.name) if self.is_mcc else self.name))
                self.ax[0].set_title(f"{title_name} @ {self.rep_e:.2f} eV", fontsize='small')
            except Exception as e:
                print(f"    ! Error updating map for {self.name}: {e}")
        
        # Also update Average Map visually if it exists
        if self.sc_avg and not self.is_mcc:
            try:
                # Calculate average by dividing sum by number of energies
                avg_data = _average_map(self.ctx, self.name, len(self.sync.all_energies))[tm]
                if self.sync.use_deconv:
                    avg_data = apply_deconvolution_to_map(
                        self.ctx['x_coords'][:len(avg_data)][tm],
                        self.ctx['y_coords'][:len(avg_data)][tm],
                        avg_data,
                        self.sync.deconv_fwhm_um,
                        self.sync.deconv_iterations,
                        self.sync.deconv_type
                    )
                if len(avg_data) == self.sc_avg.get_array().size:
                    _set_map_array(self.sc_avg, avg_data)
                    # Apply contrast scaling
                    vmin = np.nanpercentile(avg_data, self.sync.contrast_percentiles[0])
                    vmax = np.nanpercentile(avg_data, self.sync.contrast_percentiles[1])
                    if vmin == vmax: vmax = vmin + 1.0
                    self.sc_avg.set_clim(vmin, vmax)
            except: pass

        self.update_spectrum()
        if not self.is_mcc:
            self.update_histogram()
        # Ensure contrast/log is applied to new data
        self.update_contrast()
        self.fig.canvas.draw_idle()

    def update_theme(self, use_color):
        cmap = 'viridis' if use_color else 'gray'
        if self.sc_en: self.sc_en.set_cmap(cmap)
        if self.sc_avg: self.sc_avg.set_cmap(cmap)
        self.fig.canvas.draw_idle()

    def force_roi_sync(self, event):
        print(f"\n[MANUAL SYNC] Forcing ROI broadcast from {self.name}...", flush=True)
        self.sync.broadcast(self, self.current_roi, mode=self.sync.mode)
        if self.sync.status_widget:
            self.sync.status_widget.value = f"Manual Sync Complete: Synced from {self.name}."

    def on_rect_select(self, e1, e2):
        if e1 is None or e2 is None or e1.xdata is None or e2.xdata is None: return
        print(f"  [DEBUG] on_rect_select triggered on {self.name}!", flush=True)
        if e1.xdata == e2.xdata and e1.ydata == e2.ydata: return
        
        x1, x2 = sorted([e1.xdata, e2.xdata])
        y1, y2 = sorted([e1.ydata, e2.ydata])
        ext = (x1, x2, y1, y2)
        
        self.current_roi = list(ext)
        # Update local visual patch immediately
        self.rect_patch.set_xy((x1, y1))
        self.rect_patch.set_width(x2 - x1)
        self.rect_patch.set_height(y2 - y1)
        self.rect_patch.set_visible(True)
        
        self.update_spectrum()
        self.sync.broadcast(self, ext, mode='rect')

    def on_poly_select(self, verts):
        if not verts or len(verts) < 3: return
        self.current_poly = verts
        self.update_spectrum()
        self.sync.broadcast(self, verts, mode='poly')

    def on_span_select(self, xmin, xmax):
        if xmin is None or xmax is None: return
        if xmin > xmax: xmin, xmax = xmax, xmin
        
        if self.sync.use_sdd_calib:
            # ROI is in Energy (eV)
            new_roi = (xmin, xmax)
            self.sync.broadcast_energy_roi(self, new_roi)
        else:
            # ROI is in Channels (converted from approx eV)
            x1 = int(np.clip(np.floor(xmin / 10.0), 0, 255))
            x2 = int(np.clip(np.ceil(xmax / 10.0), 0, 256))
            if x1 == x2:
                if x1 < 256: x2 = x1 + 1
                else: x1 = x1 - 1
            x1, x2 = sorted([x1, x2])
            new_roi = (x1, x2)
            self.sync.broadcast_channel_roi(self, new_roi)

    def sync_to_mode(self):
        if self.sync.mode == 'rect':
            self.selector_rect.set_active(True)
            self.selector_rect.set_visible(True)
            self.rect_patch.set_visible(True)
            self.selector_poly.set_active(False)
            self.selector_poly.set_visible(False)
            self.poly_line.set_visible(False)
        else:
            self.selector_rect.set_active(False)
            self.selector_rect.set_visible(False)
            self.rect_patch.set_visible(False)
            self.selector_poly.set_active(True)
            self.selector_poly.set_visible(True)
            # Only show poly_line if we have vertices
            if len(self.current_poly) > 0:
                self.poly_line.set_visible(True)

    def update_histogram(self):
        """Plot the pixel intensity distribution (histogram, Average/Mean, SD, Median) of the displayed map.

        MCC rows draw it on ax[2]; SDD rows draw it on their dedicated extra panel (self.ax_hist).
        Supports histogram scopes:
          - 'full': All valid pixels in the trimmed map
          - 'roi': Pixels strictly inside the current spatial ROI / polygon
          - 'both': Overlay of both Full map and ROI distributions with comparative statistics
        """
        ax_hist = getattr(self, 'ax_hist', None)
        if ax_hist is None or self.s2d_rep is None:
            return
        ax_hist.clear()
        ax_hist.set_visible(True)

        if self.is_mcc:
            m_rep = self.s2d_rep
        else:
            if self.sync.use_sdd_calib:
                e1, e2 = self.sync.energy_roi
                ch1, ch2 = sdd_calib.get_calibrated_bounds(e1, e2, self.name, self.sync.sdd_calib_data)
                ch_slice = slice(ch1, ch2)
            else:
                ch1, ch2 = self.ctx['channel_roi']
                ch_slice = slice(ch1, ch2 + 1)
            m_rep = np.sum(self.s2d_rep[:, ch_slice], axis=1)

        if len(m_rep) == 0:
            ax_hist.set_title("Pixel Intensity Distribution (No Data)", fontsize='x-small')
            return

        x_all = self.ctx['x_coords'][:len(m_rep)]
        y_all = self.ctx['y_coords'][:len(m_rep)]
        tm = get_dynamic_mask(x_all, y_all, self.ctx['x_trim'], self.ctx['y_trim'])
        map_data = m_rep[tm] if np.any(tm) else m_rep
        if self.sync.use_deconv and not self.is_mcc and np.any(tm):
            map_data = apply_deconvolution_to_map(
                x_all[tm], y_all[tm], map_data,
                self.sync.deconv_fwhm_um, self.sync.deconv_iterations, self.sync.deconv_type
            )

        # Check if a valid spatial ROI or polygon is active
        has_spatial_roi = (
            (getattr(self.sync, 'mode', 'rect') == 'poly' and self.current_poly is not None and len(self.current_poly) > 2)
            or (getattr(self.sync, 'mode', 'rect') != 'poly' and self.current_roi is not None and len(self.current_roi) >= 4)
        )

        m_roi = get_dynamic_mask(
            x_all, y_all, self.ctx['x_trim'], self.ctx['y_trim'],
            roi=self.current_roi if has_spatial_roi and getattr(self.sync, 'mode', 'rect') != 'poly' else None,
            poly=self.current_poly if has_spatial_roi and getattr(self.sync, 'mode', 'rect') == 'poly' else None
        ) if has_spatial_roi else np.zeros_like(tm, dtype=bool)

        roi_in_map = m_roi[tm] if np.any(tm) else m_roi
        roi_data = map_data[roi_in_map] if (has_spatial_roi and np.any(roi_in_map)) else np.array([])

        valid_full = np.asarray(map_data, dtype=float)
        valid_full = valid_full[np.isfinite(valid_full)]

        valid_roi = np.asarray(roi_data, dtype=float)
        valid_roi = valid_roi[np.isfinite(valid_roi)]

        if self.is_mcc:
            mcc_num = int(self.name.replace('mcc', '')) if self.name.replace('mcc', '').isdigit() else None
            title_name = MCC_NAMES.get(mcc_num, self.name) if mcc_num is not None else self.name
            x_label = "Pixel Intensity"
        else:
            det_id = int(self.name.replace('sdd', '')) if 'sdd' in self.name else None
            title_name = get_sdd_label(det_id, self.ctx) if det_id else self.name
            x_label = "Pixel Intensity (counts in ROI)"

        scope = str(getattr(self.sync, 'hist_scope', 'full')).lower()

        if scope == 'roi':
            if not has_spatial_roi:
                ax_hist.set_title(f"{title_name} Pixel Distribution (No Spatial ROI Drawn)", fontsize='x-small')
                return
            if valid_roi.size == 0:
                ax_hist.set_title(f"{title_name} Pixel Distribution (ROI Empty)", fontsize='x-small')
                return
            avg_roi = float(np.mean(valid_roi))
            std_roi = float(np.std(valid_roi))
            med_roi = float(np.median(valid_roi))

            counts, _, _ = ax_hist.hist(
                valid_roi, bins=50, color='coral', edgecolor='darkred', alpha=0.75, linewidth=0.5,
                label=f"ROI Pixels (N={valid_roi.size:,})"
            )
            ax_hist.axvline(avg_roi, color='red', linestyle='--', linewidth=1.5,
                            label=f"Average / Mean: {avg_roi:.4g}")
            ax_hist.axvspan(avg_roi - std_roi, avg_roi + std_roi, color='red', alpha=0.15,
                            label=f"Std Dev (±1σ): ±{std_roi:.4g}")
            ax_hist.axvline(med_roi, color='darkgreen', linestyle=':', linewidth=1.5,
                            label=f"Median: {med_roi:.4g}")

            max_count = float(np.max(counts)) if len(counts) > 0 else 1.0
            ax_hist.set_title(
                f"Pixel Intensity Distribution ({title_name}) [ROI Only]\n"
                f"Average (Mean): {avg_roi:.4g} ± {std_roi:.4g} | Median: {med_roi:.4g}",
                fontsize='x-small'
            )

        elif scope == 'both':
            if valid_full.size == 0:
                ax_hist.set_title(f"{title_name} Pixel Distribution (Empty)", fontsize='x-small')
                return

            avg_full = float(np.mean(valid_full))
            std_full = float(np.std(valid_full))
            med_full = float(np.median(valid_full))

            # Shared bins across the full distribution range
            all_min = float(np.min(valid_full))
            all_max = float(np.max(valid_full))
            bins = 50 if all_min == all_max else np.linspace(all_min, all_max, 51)

            counts_full, _, _ = ax_hist.hist(
                valid_full, bins=bins, color='skyblue', edgecolor='steelblue', alpha=0.45, linewidth=0.5,
                label=f"Full Map (N={valid_full.size:,})"
            )
            ax_hist.axvline(avg_full, color='blue', linestyle='--', linewidth=1.3,
                            label=f"Full Mean: {avg_full:.4g}")
            ax_hist.axvline(med_full, color='navy', linestyle=':', linewidth=1.3,
                            label=f"Full Med: {med_full:.4g}")

            max_count = float(np.max(counts_full)) if len(counts_full) > 0 else 1.0

            if has_spatial_roi and valid_roi.size > 0:
                avg_roi = float(np.mean(valid_roi))
                std_roi = float(np.std(valid_roi))
                med_roi = float(np.median(valid_roi))

                counts_roi, _, _ = ax_hist.hist(
                    valid_roi, bins=bins, color='coral', edgecolor='darkred', alpha=0.65, linewidth=0.5,
                    label=f"ROI (N={valid_roi.size:,})"
                )
                ax_hist.axvline(avg_roi, color='red', linestyle='-', linewidth=1.3,
                                label=f"ROI Mean: {avg_roi:.4g}")
                ax_hist.axvline(med_roi, color='darkgreen', linestyle=':', linewidth=1.3,
                                label=f"ROI Med: {med_roi:.4g}")
                if len(counts_roi) > 0:
                    max_count = max(max_count, float(np.max(counts_roi)))

                ax_hist.set_title(
                    f"Pixel Distribution ({title_name}) [Full & ROI]\n"
                    f"Full: {avg_full:.4g}±{std_full:.4g} (med {med_full:.4g}) | ROI: {avg_roi:.4g}±{std_roi:.4g} (med {med_roi:.4g})",
                    fontsize='x-small'
                )
            else:
                roi_note = "(Draw ROI to compare)" if not has_spatial_roi else "(ROI Empty)"
                ax_hist.set_title(
                    f"Pixel Distribution ({title_name}) [Full & ROI {roi_note}]\n"
                    f"Full: {avg_full:.4g} ± {std_full:.4g} | Median: {med_full:.4g}",
                    fontsize='x-small'
                )

        else: # 'full' (default)
            if valid_full.size == 0:
                ax_hist.set_title(f"{title_name} Pixel Distribution (Empty)", fontsize='x-small')
                return

            avg_val = float(np.mean(valid_full))
            std_val = float(np.std(valid_full))
            med_val = float(np.median(valid_full))

            counts, _, _ = ax_hist.hist(
                valid_full, bins=50, color='skyblue', edgecolor='black', alpha=0.75, linewidth=0.5,
                label=f"Full Map Pixels (N={valid_full.size:,})"
            )

            ax_hist.axvline(avg_val, color='red', linestyle='--', linewidth=1.5,
                            label=f"Average / Mean: {avg_val:.4g}")
            ax_hist.axvspan(avg_val - std_val, avg_val + std_val, color='red', alpha=0.15,
                            label=f"Std Dev (±1σ): ±{std_val:.4g}")
            ax_hist.axvline(med_val, color='darkgreen', linestyle=':', linewidth=1.5,
                            label=f"Median: {med_val:.4g}")

            max_count = float(np.max(counts)) if len(counts) > 0 else 1.0
            ax_hist.set_title(
                f"Pixel Intensity Distribution ({title_name})\n"
                f"Average (Mean): {avg_val:.4g} ± {std_val:.4g} | Median: {med_val:.4g}",
                fontsize='x-small'
            )

        if self.sync.use_log_spec:
            ax_hist.set_yscale('log')
            ax_hist.set_ylim(0.8, max(max_count * 5.0, 10.0))
        else:
            ax_hist.set_yscale('linear')
            ax_hist.set_ylim(0, max_count * 1.32 if max_count > 0 else 1.0)
            ax_hist.ticklabel_format(axis='y', style='sci', scilimits=(0, 3), useMathText=True)
            ax_hist.yaxis.get_offset_text().set_fontsize(7)

        ax_hist.tick_params(axis='both', labelsize=8)
        ax_hist.set_xlabel(x_label, fontsize=8.5)
        ax_hist.set_ylabel("Pixel Count", fontsize=8.5)
        ax_hist.grid(True, linestyle=':', alpha=0.6)
        ax_hist.legend(loc='upper right', fontsize=6.5 if scope != 'both' else 6.0, framealpha=0.92, edgecolor='gray')

    def update_mcc_histogram(self):
        """Backward-compatible alias for MCC rows."""
        self.update_histogram()

    def update_spectrum(self):
        if self.is_mcc:
            self.update_histogram()
            self.fig.canvas.draw_idle()
            return
        m = get_dynamic_mask(self.ctx['x_coords'][:len(self.s2d_rep)], self.ctx['y_coords'][:len(self.s2d_rep)], self.ctx['x_trim'], self.ctx['y_trim'], 
                             roi=self.current_roi, poly=self.current_poly if self.sync.mode=='poly' else None)

        if self.sync.use_sdd_calib and self.name in self.sync.sdd_calib_data:
            gain = self.sync.sdd_calib_data[self.name].get('gain', 1.0)
            offset = self.sync.sdd_calib_data[self.name].get('offset', 0.0)
            x_axis = sdd_calib.channel_to_energy(np.arange(256), gain, offset)
            self.ax[2].set_xlabel("Energy (eV)")
        else:
            x_axis = np.arange(256) * 10.0
            self.ax[2].set_xlabel("Energy (eV)")

        if np.any(m):
            data, count = _present_sum_and_count(self.s2d_rep[m], axis=0)
            data = np.where(count > 0, data, np.nan)
            if self.line_spec: 
                self.line_spec.set_data(x_axis, data)
        else:
            if self.line_spec: 
                self.line_spec.set_data(x_axis, np.zeros(256))
        
        # Completely manual scaling to prevent X-axis expansion
        self.ax[2].relim()
        data = self.line_spec.get_ydata()
        ymax = np.max(data[np.isfinite(data)]) if np.any(np.isfinite(data)) else 0
        
        if self.sync.use_log_spec:
            self.ax[2].set_yscale('log')
            ymin = np.nanmin(data[data > 0]) if np.any(data > 0) else 1.0
            self.ax[2].set_ylim(ymin * 0.5, ymax * 1.5 if ymax > 0 else 10.0)
        else:
            self.ax[2].set_yscale('linear')
            self.ax[2].set_ylim(0, ymax * 1.1 if ymax > 0 else 1.0)
            self.ax[2].ticklabel_format(axis='y', style='sci', scilimits=(0, 3), useMathText=True)
            self.ax[2].yaxis.get_offset_text().set_fontsize(7)
            
        if self.sync.use_sdd_calib and self.name in self.sync.sdd_calib_data:
            e_min, e_max = np.min(x_axis), np.max(x_axis)
            self.ax[2].set_xlim(e_min, e_max)
        else:
            self.ax[2].set_xlim(-50.0, 2600.0)

        # Update the selector_span extents to match the current mode and limits
        if hasattr(self, 'selector_span') and self.selector_span:
            old_sync = self.sync.is_syncing
            self.sync.is_syncing = True
            try:
                if self.sync.use_sdd_calib and self.name in self.sync.sdd_calib_data:
                    self.selector_span.extents = self.sync.energy_roi
                elif self.sync.use_sdd_calib:
                    # use_sdd_calib is True but this detector has no calibration, so its x-axis is in channels.
                    # Convert energy ROI to channels.
                    ch1, ch2 = sdd_calib.get_calibrated_bounds(self.sync.energy_roi[0], self.sync.energy_roi[1], self.name, self.sync.sdd_calib_data)
                    self.selector_span.extents = (ch1 * 10.0, ch2 * 10.0)
                else:
                    self.selector_span.extents = (self.ctx['channel_roi'][0] * 10.0, self.ctx['channel_roi'][1] * 10.0)
            except Exception as e:
                print(f"  [Warning] Failed to update selector span extents in update_spectrum: {e}")
            finally:
                self.sync.is_syncing = old_sync

        if hasattr(self, 'ax_hist') and self.ax_hist is not None:
            if getattr(self.sync, 'hist_scope', 'full') in ('roi', 'both'):
                self.update_histogram()

        self.fig.canvas.draw_idle()

    def export_images(self, output_dir=None, suffix=None):
        """Manually save the current Energy Map and the Average Map in PNG and TIFF formats."""
        if not self.is_mcc and len(self.sync.all_energies) > 1:
            _check_average_map_roi(self.sync, self.ctx)
        from matplotlib.colors import LogNorm, Normalize
        cmap = 'viridis' if self.sync.use_color else 'gray'
        if self.is_mcc:
            m_rep = self.s2d_rep
        else:
            if self.sync.use_sdd_calib:
                e1, e2 = self.sync.energy_roi
                ch1, ch2 = sdd_calib.get_calibrated_bounds(e1, e2, self.name, self.sync.sdd_calib_data)
                ch_slice = slice(ch1, ch2)
            else:
                ch1, ch2 = self.ctx['channel_roi']
                ch_slice = slice(ch1, ch2 + 1)
            m_rep = np.sum(self.s2d_rep[:, ch_slice], axis=1)
            
        tm = get_dynamic_mask(self.ctx['x_coords'][:len(m_rep)], self.ctx['y_coords'][:len(m_rep)], self.ctx['x_trim'], self.ctx['y_trim'])
        
        target_dir = output_dir if output_dir else os.path.join(self.ctx['save_dir'], "Images")
        os.makedirs(target_dir, exist_ok=True)

        # Calculate global contrast limits for export
        p_low, p_high = self.sync.contrast_percentiles

        # Export Energy Map
        base_name = _image_export_base(self.ctx['scan_name'], self.name, self.sync, self.ctx)
        base_name_en = f"{base_name}_{self.rep_e:.2f}eV"
        path_en_png = _image_export_path(target_dir, f"{base_name_en}.png", suffix)
        if not path_en_png:
            print(f"    ! Export cancelled for {base_name_en}", flush=True)
            return
        base_png_no_ext, _ = os.path.splitext(path_en_png)
        path_en_tif = f"{base_png_no_ext}.tiff"
        if suffix is None and os.path.exists(path_en_tif):
            path_en_tif = get_safe_save_path(target_dir, f"{os.path.basename(base_png_no_ext)}.tiff")
        
        data_en = m_rep[tm]
        if not np.any(np.isfinite(data_en)):
            raise ValueError(f"No valid {self.name} data to export at {self.rep_e} eV.")
        vmin = np.nanpercentile(data_en, p_low)
        vmax = np.nanpercentile(data_en, p_high)
        if vmin == vmax: vmax = vmin + 1.0

        if self.sync.use_log:
            vmin = max(vmin, np.nanmin(data_en[data_en > 0]) if np.any(data_en > 0) else 1.0)
            norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        else:
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

        fig_en = Figure(figsize=(6,6))
        canvas_en = FigureCanvasAgg(fig_en)
        ax_en = fig_en.add_subplot(111)
        x_en_tm = self.ctx['x_coords'][:len(m_rep)][tm]
        y_en_tm = self.ctx['y_coords'][:len(m_rep)][tm]
        as_scatter = self.ctx.get('as_scatter_plot', False)
        marker, marker_scale = _legacy_grid_scatter_marker(self.ctx.get('path_pack', {}), x_en_tm, y_en_tm)
        image_en = _plot_legacy_grid_image(
            ax_en, self.ctx.get('path_pack', {}), x_en_tm, y_en_tm, m_rep[tm], cmap, norm
        )
        if image_en is not None:
            pass
        elif as_scatter:
            s_en = compute_optimal_scatter_size(ax_en, x_en_tm, y_en_tm, point_scale=self.sync.point_size_scale * marker_scale)
            ax_en.scatter(x_en_tm, y_en_tm, c=m_rep[tm], s=s_en,
                          cmap=cmap, norm=norm, marker=marker, edgecolors='none', rasterized=True)
        else:
            try:
                tri_en = get_masked_triangulation(x_en_tm, y_en_tm)
                if tri_en:
                    ax_en.tripcolor(tri_en, m_rep[tm],
                                     shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap, norm=norm)
                else:
                    ax_en.tripcolor(x_en_tm, y_en_tm, m_rep[tm], 
                                     shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap, norm=norm)
            except Exception:
                s_en = compute_optimal_scatter_size(ax_en, x_en_tm, y_en_tm, point_scale=self.sync.point_size_scale * marker_scale)
                ax_en.scatter(x_en_tm, y_en_tm, c=m_rep[tm], s=s_en,
                              cmap=cmap, norm=norm, marker=marker, edgecolors='none', rasterized=True)
        det_id = int(self.name.replace('sdd','')) if 'sdd' in self.name else None
        title_name = (get_sdd_label(det_id, self.ctx) if det_id else 
                     (MCC_NAMES.get(int(self.name.replace('mcc','')), self.name) if self.is_mcc else self.name))
        ax_en.set_aspect('equal'); ax_en.axis('off')
        fig_en.savefig(path_en_png, bbox_inches='tight', pad_inches=0, transparent=True, metadata={'Description': f"{title_name} @ {self.rep_e:.2f} eV"})
        try:
            fig_en.savefig(path_en_tif, bbox_inches='tight', pad_inches=0, transparent=True)
        except Exception as e:
            print(f"    ! Warning saving TIFF {path_en_tif}: {e}")
        print(f"    -> [SAVE] Energy Map ({title_name}): {path_en_png} & {path_en_tif}", flush=True)

        # Export Average Map only for multi-energy stacks (redundant for single-energy maps)
        if len(self.sync.all_energies) <= 1:
            return
        base_name_avg = f"{base_name}_StackAverage"
        path_avg_png = _image_export_path(target_dir, f"{base_name_avg}.png", suffix)
        if not path_avg_png:
            print(f"    ! Export cancelled for {base_name_avg}", flush=True)
            return
        base_avg_no_ext, _ = os.path.splitext(path_avg_png)
        path_avg_tif = f"{base_avg_no_ext}.tiff"
        if suffix is None and os.path.exists(path_avg_tif):
            path_avg_tif = get_safe_save_path(target_dir, f"{os.path.basename(base_avg_no_ext)}.tiff")
        
        m_avg = _average_map(self.ctx, self.name, len(self.sync.all_energies))
        data_avg = m_avg[tm]
        vmin = np.nanpercentile(data_avg, p_low) if len(data_avg) > 0 else 0
        vmax = np.nanpercentile(data_avg, p_high) if len(data_avg) > 0 else 1
        if vmin == vmax: vmax = vmin + 1.0

        if self.sync.use_log:
            vmin = max(vmin, np.nanmin(data_avg[data_avg > 0]) if np.any(data_avg > 0) else 1.0)
            norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
        else:
            norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

        fig_avg = Figure(figsize=(6,6))
        canvas_avg = FigureCanvasAgg(fig_avg)
        ax_avg = fig_avg.add_subplot(111)
        x_avg_tm = self.ctx['x_coords'][:len(m_avg)][tm]
        y_avg_tm = self.ctx['y_coords'][:len(m_avg)][tm]
        marker, marker_scale = _legacy_grid_scatter_marker(self.ctx.get('path_pack', {}), x_avg_tm, y_avg_tm)
        image_avg = _plot_legacy_grid_image(
            ax_avg, self.ctx.get('path_pack', {}), x_avg_tm, y_avg_tm, m_avg[tm], cmap, norm
        )
        if image_avg is not None:
            pass
        elif as_scatter:
            s_avg = compute_optimal_scatter_size(ax_avg, x_avg_tm, y_avg_tm, point_scale=self.sync.point_size_scale * marker_scale)
            ax_avg.scatter(x_avg_tm, y_avg_tm, c=m_avg[tm], s=s_avg,
                           cmap=cmap, norm=norm, marker=marker, edgecolors='none', rasterized=True)
        else:
            try:
                tri_avg = get_masked_triangulation(x_avg_tm, y_avg_tm)
                if tri_avg:
                    ax_avg.tripcolor(tri_avg, m_avg[tm],
                                     shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap, norm=norm)
                else:
                    ax_avg.tripcolor(x_avg_tm, y_avg_tm, m_avg[tm], 
                                     shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap, norm=norm)
            except Exception:
                s_avg = compute_optimal_scatter_size(ax_avg, x_avg_tm, y_avg_tm, point_scale=self.sync.point_size_scale * marker_scale)
                ax_avg.scatter(x_avg_tm, y_avg_tm, c=m_avg[tm], s=s_avg,
                               cmap=cmap, norm=norm, marker=marker, edgecolors='none', rasterized=True)
        ax_avg.set_aspect('equal'); ax_avg.axis('off')
        fig_avg.savefig(path_avg_png, bbox_inches='tight', pad_inches=0, transparent=True, metadata={'Description': f"{title_name} - Stack Average"})
        try:
            fig_avg.savefig(path_avg_tif, bbox_inches='tight', pad_inches=0, transparent=True)
        except Exception as e:
            print(f"    ! Warning saving TIFF {path_avg_tif}: {e}")
        print(f"    -> [SAVE] Average Map ({title_name}): {path_avg_png} & {path_avg_tif}", flush=True)

        # Export Histogram Figure
        try:
            self.export_histogram_figure(target_dir=target_dir, suffix=suffix)
        except Exception as e:
            print(f"    ! Warning saving Histogram for {self.name}: {e}", flush=True)

    def export_histogram_figure(self, target_dir=None, suffix=None):
        """Export the histogram figure for this detector as a high-resolution PNG."""
        if target_dir is None:
            target_dir = os.path.join(self.ctx['save_dir'], "Images")
        os.makedirs(target_dir, exist_ok=True)

        if self.is_mcc:
            m_rep = self.s2d_rep
            mcc_num = int(self.name.replace('mcc', '')) if self.name.replace('mcc', '').isdigit() else None
            title_name = MCC_NAMES.get(mcc_num, self.name) if mcc_num is not None else self.name
            x_label = "Pixel Intensity"
        else:
            if self.sync.use_sdd_calib:
                e1, e2 = self.sync.energy_roi
                ch1, ch2 = sdd_calib.get_calibrated_bounds(e1, e2, self.name, self.sync.sdd_calib_data)
                ch_slice = slice(ch1, ch2)
            else:
                ch1, ch2 = self.ctx['channel_roi']
                ch_slice = slice(ch1, ch2 + 1)
            m_rep = np.sum(self.s2d_rep[:, ch_slice], axis=1)
            det_id = int(self.name.replace('sdd', '')) if 'sdd' in self.name else None
            title_name = get_sdd_label(det_id, self.ctx) if det_id else self.name
            x_label = "Pixel Intensity (counts in ROI)"

        if len(m_rep) == 0:
            return

        x_all = self.ctx['x_coords'][:len(m_rep)]
        y_all = self.ctx['y_coords'][:len(m_rep)]
        tm = get_dynamic_mask(x_all, y_all, self.ctx['x_trim'], self.ctx['y_trim'])
        map_data = m_rep[tm] if np.any(tm) else m_rep
        if self.sync.use_deconv and not self.is_mcc and np.any(tm):
            map_data = apply_deconvolution_to_map(
                x_all[tm], y_all[tm], map_data,
                self.sync.deconv_fwhm_um, self.sync.deconv_iterations, self.sync.deconv_type
            )

        has_spatial_roi = (
            (getattr(self.sync, 'mode', 'rect') == 'poly' and self.current_poly is not None and len(self.current_poly) > 2)
            or (getattr(self.sync, 'mode', 'rect') != 'poly' and self.current_roi is not None and len(self.current_roi) >= 4)
        )

        m_roi = get_dynamic_mask(
            x_all, y_all, self.ctx['x_trim'], self.ctx['y_trim'],
            roi=self.current_roi if has_spatial_roi and getattr(self.sync, 'mode', 'rect') != 'poly' else None,
            poly=self.current_poly if has_spatial_roi and getattr(self.sync, 'mode', 'rect') == 'poly' else None
        ) if has_spatial_roi else np.zeros_like(tm, dtype=bool)

        roi_in_map = m_roi[tm] if np.any(tm) else m_roi
        roi_data = map_data[roi_in_map] if (has_spatial_roi and np.any(roi_in_map)) else np.array([])

        valid_full = np.asarray(map_data, dtype=float)
        valid_full = valid_full[np.isfinite(valid_full)]
        valid_roi = np.asarray(roi_data, dtype=float)
        valid_roi = valid_roi[np.isfinite(valid_roi)]

        scope = str(getattr(self.sync, 'hist_scope', 'full')).lower()

        fig_hist = Figure(figsize=(6, 4.5), dpi=150)
        canvas_hist = FigureCanvasAgg(fig_hist)
        ax = fig_hist.add_subplot(111)

        max_count = 1.0
        if scope == 'roi' and has_spatial_roi and valid_roi.size > 0:
            avg_roi = float(np.mean(valid_roi))
            std_roi = float(np.std(valid_roi))
            med_roi = float(np.median(valid_roi))
            counts, _, _ = ax.hist(
                valid_roi, bins=50, color='coral', edgecolor='darkred', alpha=0.75, linewidth=0.5,
                label=f"ROI Pixels (N={valid_roi.size:,})"
            )
            ax.axvline(avg_roi, color='red', linestyle='--', linewidth=1.5, label=f"Average: {avg_roi:.4g}")
            ax.axvspan(avg_roi - std_roi, avg_roi + std_roi, color='red', alpha=0.15, label=f"Std Dev (±1σ): ±{std_roi:.4g}")
            ax.axvline(med_roi, color='darkgreen', linestyle=':', linewidth=1.5, label=f"Median: {med_roi:.4g}")
            max_count = float(np.max(counts)) if len(counts) > 0 else 1.0
            ax.set_title(f"Pixel Intensity Distribution ({title_name}) [ROI Only]\nAverage: {avg_roi:.4g} ± {std_roi:.4g} | Median: {med_roi:.4g}", fontsize=9)
        elif scope == 'both' and valid_full.size > 0:
            avg_full = float(np.mean(valid_full))
            std_full = float(np.std(valid_full))
            med_full = float(np.median(valid_full))
            all_min = float(np.min(valid_full))
            all_max = float(np.max(valid_full))
            bins = 50 if all_min == all_max else np.linspace(all_min, all_max, 51)
            counts_full, _, _ = ax.hist(
                valid_full, bins=bins, color='skyblue', edgecolor='steelblue', alpha=0.45, linewidth=0.5,
                label=f"Full Map (N={valid_full.size:,})"
            )
            ax.axvline(avg_full, color='blue', linestyle='--', linewidth=1.3, label=f"Full Mean: {avg_full:.4g}")
            ax.axvline(med_full, color='navy', linestyle=':', linewidth=1.3, label=f"Full Median: {med_full:.4g}")
            max_count = float(np.max(counts_full)) if len(counts_full) > 0 else 1.0

            if has_spatial_roi and valid_roi.size > 0:
                avg_roi = float(np.mean(valid_roi))
                std_roi = float(np.std(valid_roi))
                med_roi = float(np.median(valid_roi))
                counts_roi, _, _ = ax.hist(
                    valid_roi, bins=bins, color='coral', edgecolor='darkred', alpha=0.65, linewidth=0.5,
                    label=f"ROI (N={valid_roi.size:,})"
                )
                ax.axvline(avg_roi, color='red', linestyle='-', linewidth=1.3, label=f"ROI Mean: {avg_roi:.4g}")
                ax.axvline(med_roi, color='darkgreen', linestyle=':', linewidth=1.3, label=f"ROI Median: {med_roi:.4g}")
                if len(counts_roi) > 0:
                    max_count = max(max_count, float(np.max(counts_roi)))
                ax.set_title(f"Pixel Distribution ({title_name}) [Full & ROI]\nFull: {avg_full:.4g}±{std_full:.4g} | ROI: {avg_roi:.4g}±{std_roi:.4g}", fontsize=9)
            else:
                ax.set_title(f"Pixel Distribution ({title_name}) [Full Map]\nAverage: {avg_full:.4g} ± {std_full:.4g} | Median: {med_full:.4g}", fontsize=9)
        elif valid_full.size > 0:
            avg_val = float(np.mean(valid_full))
            std_val = float(np.std(valid_full))
            med_val = float(np.median(valid_full))
            counts, _, _ = ax.hist(
                valid_full, bins=50, color='skyblue', edgecolor='black', alpha=0.75, linewidth=0.5,
                label=f"Full Map Pixels (N={valid_full.size:,})"
            )
            ax.axvline(avg_val, color='red', linestyle='--', linewidth=1.5, label=f"Average: {avg_val:.4g}")
            ax.axvspan(avg_val - std_val, avg_val + std_val, color='red', alpha=0.15, label=f"Std Dev (±1σ): ±{std_val:.4g}")
            ax.axvline(med_val, color='darkgreen', linestyle=':', linewidth=1.5, label=f"Median: {med_val:.4g}")
            max_count = float(np.max(counts)) if len(counts) > 0 else 1.0
            ax.set_title(f"Pixel Intensity Distribution ({title_name})\nAverage: {avg_val:.4g} ± {std_val:.4g} | Median: {med_val:.4g}", fontsize=9)

        if self.sync.use_log_spec:
            ax.set_yscale('log')
            ax.set_ylim(0.8, max(max_count * 5.0, 10.0))
        else:
            ax.set_yscale('linear')
            ax.set_ylim(0, max_count * 1.32 if max_count > 0 else 1.0)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 3), useMathText=True)
            ax.yaxis.get_offset_text().set_fontsize(7)

        ax.tick_params(axis='both', labelsize=8)
        ax.set_xlabel(x_label, fontsize=8.5)
        ax.set_ylabel("Pixel Count", fontsize=8.5)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.6)
        fig_hist.tight_layout()

        base_name = _image_export_base(self.ctx['scan_name'], self.name, self.sync, self.ctx)
        hist_base = f"{base_name}_Histogram"
        path_hist_png = _image_export_path(target_dir, f"{hist_base}.png", suffix)
        if path_hist_png:
            fig_hist.savefig(path_hist_png, bbox_inches='tight', dpi=150)
            print(f"    -> [SAVE] Histogram ({title_name}): {path_hist_png}", flush=True)

    def plot(self):
        # Use a unique but persistent figure ID for each detector
        fig_id = f"dash_{self.name}_{id(self.sync)}"
        is_single_energy = (len(self.sync.all_energies) <= 1)
        if is_single_energy:
            if self.is_mcc:
                # [Map, Histogram]
                self.fig, axes_n = plt.subplots(1, 2, figsize=(7.5, 3.36), num=fig_id)
                self.ax = [axes_n[0], None, axes_n[1]]
                self.ax_hist = axes_n[1]
                sub_adj = dict(left=0.08, right=0.96, bottom=0.20, top=0.84, wspace=0.24)
            else:
                # [Map, XRD Spectrum, Histogram]
                self.fig, axes_n = plt.subplots(1, 3, figsize=(10.5, 3.36), num=fig_id)
                self.ax = [axes_n[0], None, axes_n[1]]
                self.ax_hist = axes_n[2]
                sub_adj = dict(left=0.06, right=0.97, bottom=0.20, top=0.85, wspace=0.28)
        else:
            if self.is_mcc:
                # [Map, Stack Average, Histogram]
                self.fig, axes_n = plt.subplots(1, 3, figsize=(10.5, 3.36), num=fig_id)
                self.ax = list(axes_n)
                self.ax_hist = axes_n[2]
                sub_adj = dict(left=0.06, right=0.97, bottom=0.20, top=0.85, wspace=0.18)
            else:
                # [Map, Stack Average, XRD Spectrum, Histogram]
                self.fig, axes_n = plt.subplots(1, 4, figsize=(13.8, 3.36), num=fig_id)
                self.ax = [axes_n[0], axes_n[1], axes_n[2]]
                self.ax_hist = axes_n[3]
                sub_adj = dict(left=0.045, right=0.985, bottom=0.20, top=0.85, wspace=0.30)
        self.fig.subplots_adjust(**sub_adj)
        cmap = 'viridis' if self.sync.use_color else 'gray'
        
        if self.is_mcc:
            m_rep = self.s2d_rep
        else:
            if self.sync.use_sdd_calib:
                e1, e2 = self.sync.energy_roi
                ch1, ch2 = sdd_calib.get_calibrated_bounds(e1, e2, self.name, self.sync.sdd_calib_data)
                ch_slice = slice(ch1, ch2)
            else:
                ch1, ch2 = self.ctx['channel_roi']
                ch_slice = slice(ch1, ch2 + 1)
            m_rep = np.sum(self.s2d_rep[:, ch_slice], axis=1)
            
        tm = get_dynamic_mask(self.ctx['x_coords'][:len(m_rep)], self.ctx['y_coords'][:len(m_rep)], self.ctx['x_trim'], self.ctx['y_trim'])
        m_rep_plot = m_rep[tm]
        x_rep_tm = self.ctx['x_coords'][:len(m_rep)][tm]
        y_rep_tm = self.ctx['y_coords'][:len(m_rep)][tm]
        if self.sync.use_deconv and not self.is_mcc:
            m_rep_plot = apply_deconvolution_to_map(
                x_rep_tm,
                y_rep_tm,
                m_rep_plot,
                self.sync.deconv_fwhm_um,
                self.sync.deconv_iterations,
                self.sync.deconv_type
            )
            
        as_scatter = self.ctx.get('as_scatter_plot', False)
        marker, marker_scale = _legacy_grid_scatter_marker(self.ctx.get('path_pack', {}), x_rep_tm, y_rep_tm)
        self.sc_en = _plot_legacy_grid_image(
            self.ax[0], self.ctx.get('path_pack', {}), x_rep_tm, y_rep_tm, m_rep_plot, cmap
        )
        if self.sc_en is not None:
            pass
        elif as_scatter:
            s_en = compute_optimal_scatter_size(self.ax[0], x_rep_tm, y_rep_tm, point_scale=self.sync.point_size_scale * marker_scale)
            self.sc_en = self.ax[0].scatter(x_rep_tm, y_rep_tm,
                                            c=m_rep_plot, s=s_en, cmap=cmap, marker=marker, edgecolors='none', rasterized=True)
            self.scatter_size_updaters.append(attach_dynamic_scatter_resizer(
                self.ax[0], self.sc_en, x_rep_tm, y_rep_tm, lambda: self.sync.point_size_scale * marker_scale
            ))
        else:
            tri_en = get_masked_triangulation(x_rep_tm, y_rep_tm)
            if tri_en is not None:
                self.sc_en = self.ax[0].tripcolor(tri_en, m_rep_plot, 
                                            shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap)
            else:
                try:
                    self.sc_en = self.ax[0].tripcolor(x_rep_tm, y_rep_tm, m_rep_plot,
                                                shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap)
                except Exception:
                    s_en = compute_optimal_scatter_size(self.ax[0], x_rep_tm, y_rep_tm, point_scale=self.sync.point_size_scale * marker_scale)
                    self.sc_en = self.ax[0].scatter(x_rep_tm, y_rep_tm,
                                                    c=m_rep_plot, s=s_en, cmap=cmap, marker=marker, edgecolors='none', rasterized=True)
                    self.scatter_size_updaters.append(attach_dynamic_scatter_resizer(
                        self.ax[0], self.sc_en, x_rep_tm, y_rep_tm, lambda: self.sync.point_size_scale * marker_scale
                    ))
        plt.colorbar(self.sc_en, ax=self.ax[0]); self.ax[0].set_aspect('equal')
        
        # Explicitly set limits to the data range to avoid expansion from patches
        if np.any(tm):
            x_data = x_rep_tm
            y_data = y_rep_tm
            if len(x_data) > 0 and len(y_data) > 0:
                self.ax[0].set_xlim(np.min(x_data), np.max(x_data))
                self.ax[0].set_ylim(np.min(y_data), np.max(y_data))
            
        det_id = int(self.name.replace('sdd','')) if 'sdd' in self.name else None
        title_name = (get_sdd_label(det_id, self.ctx) if det_id else 
                     (MCC_NAMES.get(int(self.name.replace('mcc','')), self.name) if self.is_mcc else self.name))
        self.ax[0].set_title(f"{title_name} @ {self.rep_e:.2f} eV", fontsize='small')
        self.ax[0].set_xlabel("X (mm)")
        self.ax[0].set_ylabel("Y (mm)")
        
        if not is_single_energy and self.ax[1] is not None:
            m_avg = _average_map(self.ctx, self.name, len(self.sync.all_energies))
            m_avg_plot = m_avg[tm]
            x_avg_tm = self.ctx['x_coords'][:len(m_avg)][tm]
            y_avg_tm = self.ctx['y_coords'][:len(m_avg)][tm]
            avg_marker, avg_marker_scale = _legacy_grid_scatter_marker(self.ctx.get('path_pack', {}), x_avg_tm, y_avg_tm)
            if self.sync.use_deconv and not self.is_mcc:
                m_avg_plot = apply_deconvolution_to_map(
                    x_avg_tm,
                    y_avg_tm,
                    m_avg_plot,
                    self.sync.deconv_fwhm_um,
                    self.sync.deconv_iterations,
                    self.sync.deconv_type
                )
                
            self.sc_avg = _plot_legacy_grid_image(
                self.ax[1], self.ctx.get('path_pack', {}), x_avg_tm, y_avg_tm, m_avg_plot, cmap
            )
            if self.sc_avg is not None:
                pass
            elif as_scatter:
                s_avg = compute_optimal_scatter_size(self.ax[1], x_avg_tm, y_avg_tm, point_scale=self.sync.point_size_scale * avg_marker_scale)
                self.sc_avg = self.ax[1].scatter(x_avg_tm, y_avg_tm,
                                                 c=m_avg_plot, s=s_avg, cmap=cmap, marker=avg_marker, edgecolors='none', rasterized=True)
                self.scatter_size_updaters.append(attach_dynamic_scatter_resizer(
                    self.ax[1], self.sc_avg, x_avg_tm, y_avg_tm, lambda: self.sync.point_size_scale * avg_marker_scale
                ))
            else:
                tri_avg = get_masked_triangulation(x_avg_tm, y_avg_tm)
                if tri_avg is not None:
                    self.sc_avg = self.ax[1].tripcolor(tri_avg, m_avg_plot,
                                                 shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap)
                else:
                    try:
                        self.sc_avg = self.ax[1].tripcolor(x_avg_tm, y_avg_tm, m_avg_plot,
                                                     shading='gouraud', edgecolors='none', rasterized=True, cmap=cmap)
                    except Exception:
                        s_avg = compute_optimal_scatter_size(self.ax[1], x_avg_tm, y_avg_tm, point_scale=self.sync.point_size_scale * avg_marker_scale)
                        self.sc_avg = self.ax[1].scatter(x_avg_tm, y_avg_tm,
                                                         c=m_avg_plot, s=s_avg, cmap=cmap, marker=avg_marker, edgecolors='none', rasterized=True)
                        self.scatter_size_updaters.append(attach_dynamic_scatter_resizer(
                            self.ax[1], self.sc_avg, x_avg_tm, y_avg_tm, lambda: self.sync.point_size_scale * avg_marker_scale
                        ))
            plt.colorbar(self.sc_avg, ax=self.ax[1]); self.ax[1].set_aspect('equal')
            
            if np.any(tm):
                x_data = self.ctx['x_coords'][:len(m_avg)][tm]
                y_data = self.ctx['y_coords'][:len(m_avg)][tm]
                if len(x_data) > 0 and len(y_data) > 0:
                    self.ax[1].set_xlim(np.min(x_data), np.max(x_data))
                    self.ax[1].set_ylim(np.min(y_data), np.max(y_data))
                
            self.ax[1].set_title(f"Stack Average", fontsize='small')
            self.ax[1].set_xlabel("X (mm)")
            self.ax[1].set_ylabel("Y (mm)")
        else:
            self.sc_avg = None
        
        p_rect = plt.Rectangle((self.current_roi[0], self.current_roi[2]), self.current_roi[1]-self.current_roi[0], 
                             self.current_roi[3]-self.current_roi[2], lw=3, ec='r', fc='none', ls='--',
                             zorder=100, clip_on=False)
        self.ax[0].add_patch(p_rect); self.rect_patch = p_rect
        p_poly, = self.ax[0].plot([], [], 'r--', lw=1.5, zorder=101, visible=False)
        self.poly_line = p_poly
        
        # Initializing selectors with transparent props to avoid double-rendering on top of our patches
        self.selector_rect = RectangleSelector(self.ax[0], self.on_rect_select, props=dict(fc='none', ec='none'), interactive=True, useblit=False)
        # props for PolygonSelector markers (the circles) to be red
        self.selector_poly = PolygonSelector(self.ax[0], self.on_poly_select, useblit=False, 
                                            props=dict(color='red', markeredgecolor='red', markerfacecolor='red', alpha=0.5))
        self.sync_to_mode() 
        
        if is_single_energy:
            sync_btn_rect = [0.36, 0.88, 0.20, 0.05] if self.is_mcc else [0.12, 0.88, 0.14, 0.05]
        else:
            sync_btn_rect = [0.42, 0.88, 0.15, 0.05] if self.is_mcc else [0.20, 0.88, 0.10, 0.05]
        ax_sync_roi = self.fig.add_axes(sync_btn_rect)
        self.btn_sync_roi = Button(ax_sync_roi, 'Sync Map ROI', color='lightgreen', hovercolor='lime')
        self.btn_sync_roi.on_clicked(self.force_roi_sync); self.btn_sync_roi.label.set_fontsize(7)

        if self.is_mcc:
            self.update_histogram()
            if np.any(tm):
                valid_mcc = m_rep_plot[np.isfinite(m_rep_plot)]
                if valid_mcc.size > 0:
                    avg_v = float(np.mean(valid_mcc))
                    std_v = float(np.std(valid_mcc))
                    med_v = float(np.median(valid_mcc))
                    print(
                        f"  [{title_name} ({self.name}) @ {self.rep_e:.2f} eV] "
                        f"Pixel Intensity -> Average (Mean): {avg_v:.4g} ± {std_v:.4g} (SD) | "
                        f"Median: {med_v:.4g} | Min: {np.min(valid_mcc):.4g} | Max: {np.max(valid_mcc):.4g} | N={valid_mcc.size:,} px"
                    )
            # Use identical layout to SDD maps so MCC maps perfectly match their size/position
            self.fig.subplots_adjust(**sub_adj)
            try:
                mplcursors.cursor(self.sc_en, hover=True).connect("add", _mark_hover_annotation)
            except Exception:
                pass
            self.fig.canvas.mpl_connect('button_press_event', _on_dashboard_click)
            try:
                self.fig.canvas.draw_idle()
            except Exception:
                pass
            return

        m_roi = get_dynamic_mask(self.ctx['x_coords'][:len(self.s2d_rep)], self.ctx['y_coords'][:len(self.s2d_rep)], self.ctx['x_trim'], self.ctx['y_trim'], 
                                roi=self.current_roi, poly=self.current_poly if self.sync.mode=='poly' else None)
        if self.sync.use_sdd_calib and self.name in self.sync.sdd_calib_data:
            gain = self.sync.sdd_calib_data[self.name].get('gain', 1.0)
            offset = self.sync.sdd_calib_data[self.name].get('offset', 0.0)
            x_axis = sdd_calib.channel_to_energy(np.arange(256), gain, offset)
            self.ax[2].set_xlabel("Energy (eV)")
        else:
            x_axis = np.arange(256) * 10.0
            self.ax[2].set_xlabel("Energy (eV)")
        self.ax[2].set_ylabel("PFY Counts")

        # Calculate initial spectrum for the ROI
        if np.any(m_roi):
            s_sum, count = _present_sum_and_count(self.s2d_rep[m_roi], axis=0)
            s_sum = np.where(count > 0, s_sum, np.nan)
        else:
            s_sum = np.zeros(256)

        self.line_spec, = self.ax[2].plot(x_axis, s_sum, color='blue', lw=1)
        
        self.ax[2].set_title("Spectrum (ROI Sum)\nDrag to set ROI", fontsize='x-small')
        
        self.selector_span = SpanSelector(self.ax[2], self.on_span_select, 'horizontal', useblit=False,
                                         props=dict(alpha=0.3, facecolor='red'), interactive=True, drag_from_anywhere=True)
        
        if self.sync.use_sdd_calib:
            self.selector_span.extents = self.sync.energy_roi
            if len(x_axis) > 0:
                self.ax[2].set_xlim(np.min(x_axis), np.max(x_axis))
        else:
            self.selector_span.extents = (self.ctx['channel_roi'][0] * 10.0, self.ctx['channel_roi'][1] * 10.0)
            self.ax[2].set_xlim(-50.0, 2600.0)
        
        self.ax[2].set_xmargin(0)
        self.ax[2].set_autoscalex_on(False)
        self.ax[2].set_ylim(bottom=0)
        self.ax[2].tick_params(axis='both', labelsize=8.5)
        if not self.sync.use_log_spec:
            self.ax[2].ticklabel_format(axis='y', style='sci', scilimits=(0, 3), useMathText=True)
            self.ax[2].yaxis.get_offset_text().set_fontsize(7)
        
        # Tighten margins and spacing to ensure the 3rd plot is pulled inward
        self.fig.subplots_adjust(**sub_adj)
        # Pixel intensity distribution (histogram + average/SD/median) of the displayed SDD map
        self.update_histogram()
        mplcursors.cursor(self.sc_en, hover=True).connect("add", _mark_hover_annotation)
        cur_xrf = mplcursors.cursor(self.line_spec, hover=True)
        cur_xrf.connect("add", _mark_hover_annotation)
        @cur_xrf.connect("add")
        def _on_xrf_hover(sel):
            sel.annotation.set_text(f"Energy: {sel.target[0]:.1f} eV\nPFY Counts: {sel.target[1]:.2f}")
            sel.annotation.get_bbox_patch().set(fc="white", alpha=0.92, edgecolor='navy', boxstyle="round,pad=0.4")
            sel.annotation.set_color('black')
            sel.annotation.set_zorder(1000)
        
        # Enable double-click to copy to clipboard
        self.fig.canvas.mpl_connect('button_press_event', _on_dashboard_click)
        try:
            self.fig.canvas.draw_idle()
        except Exception:
            pass

class SummaryDashboard:
    def __init__(self, sync_obj, context):
        self.sync, self.ctx = sync_obj, context
        self.image_export_panel = widgets.VBox([])
        self.pca_export_panel = widgets.VBox([])
        self.xanes_export_panel = widgets.VBox([])
        self.fig, self.ax = None, []
        self.btn_theme = None
        self.det_lines_raw = {}
        self.det_lines_norm = {}
        self.avg_line_raw = None
        self.avg_line_norm = None
        self.selected_avg_line_raw = None
        self.selected_avg_line_norm = None
        self.chk_sdd = None
        self.btn_toggle = None
        self.slider_energy = None
        self.mcc_lines_raw = {}
        self.mcc_lines_norm = {}
        self.current_roi = sync_obj.current_roi
        self.current_poly = sync_obj.current_poly
        self.mode = sync_obj.mode

    def _spectrum_legend(self, axis, extra_axis=None):
        from textwrap import fill

        lines, labels = axis.get_legend_handles_labels()
        if extra_axis is not None:
            extra_lines, extra_labels = extra_axis.get_legend_handles_labels()
            lines += extra_lines
            labels += extra_labels
        if lines:
            axis.legend(
                lines, [fill(label, width=38) for label in labels],
                fontsize='xx-small', loc='upper right',
            )

    def _reserve_legend_space(self):
        renderer = self.fig.canvas.get_renderer()
        for axis in self.ax.flat:
            legend = axis.get_legend()
            if legend is None:
                continue
            legend_box = legend.get_window_extent(renderer)
            data_fraction = (legend_box.y0 - axis.bbox.y0 - 4) / axis.bbox.height
            if data_fraction <= 0:
                raise ValueError("The XANES plot is too short to fit its legend.")
            for data_axis in axis._twinned_axes.get_siblings(axis):
                values = [
                    np.asarray(line.get_ydata(), dtype=float)
                    for line in data_axis.get_lines() if line.get_visible()
                ]
                if not values:
                    continue
                finite = np.concatenate(values)
                finite = finite[np.isfinite(finite)]
                if not finite.size:
                    continue
                bottom, top = data_axis.get_ylim()
                required_top = bottom + (finite.max() - bottom) / data_fraction
                if required_top > top:
                    data_axis.set_ylim(bottom, required_top)

    def on_slider_change(self, val):
        new_idx = int(val)
        if new_idx != self.sync.energy_idx:
            self.sync.broadcast_energy(new_idx)

    def toggle_theme(self, event):
        self.sync.broadcast_theme()
        if self.btn_theme is not None:
            self.btn_theme.label.set_text("Switch to Gray" if self.sync.use_color else "Switch to Color")
        self.fig.canvas.draw_idle()

    def toggle_selection_mode(self, event):
        new_mode = 'poly' if self.sync.mode == 'rect' else 'rect'
        source_dash = self.sync.dashboards[0] if self.sync.dashboards else None
        self.sync.broadcast(source_dash, self.sync.current_poly if new_mode == 'poly' else self.sync.current_roi, mode=new_mode)
        if self.btn_toggle is not None:
            self.btn_toggle.label.set_text("Switch Polygon ROI Selection" if new_mode == 'rect' else "Switch Rectangle ROI Selection")
        self.fig.canvas.draw_idle()

    def update_plots(self, roi, poly, mode, autoscale_y=True):
        # print(f"\n[DEBUG] update_plots entered! Mode={mode}, AutoScale={autoscale_y}", flush=True)
        self.current_roi, self.current_poly, self.mode = roi, poly, mode
        mask = get_dynamic_mask(self.ctx['x_coords'], self.ctx['y_coords'], self.ctx['x_trim'], self.ctx['y_trim'], roi=roi, poly=poly if mode=='poly' else None)
        # Ensure mask is flattened to match the pixel dimension of stack_maps
        mask_flat = mask.flatten()
        num_pixels_in_mask = np.sum(mask_flat)
        # print(f"  -> SUMMARY REFRESH: {num_pixels_in_mask} pixels in mask. Mode: {mode}", flush=True)
        
        raw_summaries = {}
        # 1. Update Raw SDD Lines (Sum)
        try:
            for det, line in self.det_lines_raw.items():
                if line is None: continue
                stack_data = self.ctx['stack_maps'][det] # (energy, num_pixels)
                
                # Slice only the pixels in the mask and sum across pixels
                m_slice = mask_flat[:stack_data.shape[1]]
                if np.any(m_slice):
                    totals, counts = _present_sum_and_count(stack_data[:, m_slice], axis=1)
                    data = np.where(counts > 0, totals, np.nan)
                else:
                    data = np.zeros(stack_data.shape[0])
                
                line.set_ydata(data)
                raw_summaries[det] = data
        except Exception as e:
            print(f"  [Summary] Error in Raw Lines: {e}")
        
        # Active SDD selection for Selected Average
        selected_dets = getattr(self.sync, 'selected_detectors', None)
        if selected_dets is None:
            selected_dets = list(self.ctx['detector_names'])
            self.sync.selected_detectors = selected_dets

        # Calculate new averages from fresh sums
        if raw_summaries:
            raw_avg_all = _present_mean(np.asarray(list(raw_summaries.values())), axis=0)
            if self.avg_line_raw:
                self.avg_line_raw.set_ydata(raw_avg_all)

            raw_sel_list = [raw_summaries[d] for d in selected_dets if d in raw_summaries]
            if raw_sel_list:
                raw_avg_sel = _present_mean(np.asarray(raw_sel_list), axis=0)
            else:
                raw_avg_sel = raw_avg_all

            if hasattr(self, 'selected_avg_line_raw') and self.selected_avg_line_raw is not None:
                self.selected_avg_line_raw.set_ydata(raw_avg_sel)
                sel_label = f"Selected Avg ({'+'.join(selected_dets)})"
                self.selected_avg_line_raw.set_label(sel_label)
                if hasattr(self, 'ax') and self.ax is not None and len(self.ax) > 0:
                    try:
                        ax_raw = self.ax[0, 0] if (hasattr(self.ax, 'ndim') and self.ax.ndim == 2) else self.ax[0]
                        self._spectrum_legend(ax_raw)
                    except Exception: pass

        # 2. Update MCC Lines (Mean)
        mcc_summaries_raw = {}
        mcc1_data = None
        if self.ctx['mcc_channels']:
            for ch in self.ctx['mcc_channels']:
                mcc_key = f'mcc{ch}'
                if mcc_key in self.ctx['mcc_maps']:
                    mcc_array = self.ctx['mcc_maps'][mcc_key]
                    data = (_present_mean(mcc_array[:, mask], axis=1) if np.any(mask)
                            else np.zeros(mcc_array.shape[0]))
                    mcc_summaries_raw[ch] = data
                    if ch == 1: mcc1_data = data
                    
                    line = self.mcc_lines_raw.get(ch)
                    if line: line.set_ydata(data)

        if getattr(self, 'ext_i0_line_raw', None) is not None and self.ctx.get('ext_i0_values') is not None:
            self.ext_i0_line_raw.set_ydata(self.ctx['ext_i0_values'])

        # 3. Update Normalized SDD Lines (Raw / MCC1 / Ext I0)
        active_i0 = None
        if self.ctx.get('ext_i0_values') is not None:
            active_i0 = np.abs(self.ctx['ext_i0_values'].copy())
        elif mcc1_data is not None:
            active_i0 = np.abs(mcc1_data.copy())

        if active_i0 is not None:
            i0_safe = np.where(np.isfinite(active_i0) & (active_i0 > 0), active_i0, np.nan)
            if getattr(self, 'ext_i0_line_norm', None) is not None:
                self.ext_i0_line_norm.set_ydata(np.where(np.isfinite(i0_safe), 1.0, np.nan))
            norm_summaries_dict = {}
            try:
                for det, line in self.det_lines_norm.items():
                    if line is None: continue
                    raw_data = raw_summaries.get(det, np.zeros_like(i0_safe))
                    norm_data = raw_data / i0_safe
                    if getattr(self.sync, 'ipfy_mode', False):
                        # Invert and shift to make positive with a 500 unit baseline
                        norm_data = -norm_data
                        finite = norm_data[np.isfinite(norm_data)]
                        offset = np.abs(np.min(finite)) + 500 if finite.size else 0
                        norm_data += offset
                    line.set_ydata(norm_data)
                    norm_summaries_dict[det] = norm_data
            except Exception as e:
                print(f"  [Summary] Error in Norm Lines: {e}")
            
            try:
                if norm_summaries_dict:
                    norm_avg_all = _present_mean(np.asarray(list(norm_summaries_dict.values())), axis=0)
                    if self.avg_line_norm:
                        self.avg_line_norm.set_ydata(norm_avg_all)

                    norm_sel_list = [norm_summaries_dict[d] for d in selected_dets if d in norm_summaries_dict]
                    if norm_sel_list:
                        norm_avg_sel = _present_mean(np.asarray(norm_sel_list), axis=0)
                    else:
                        norm_avg_sel = norm_avg_all

                    if hasattr(self, 'selected_avg_line_norm') and self.selected_avg_line_norm is not None:
                        self.selected_avg_line_norm.set_ydata(norm_avg_sel)
                        sel_label = f"Selected Avg ({'+'.join(selected_dets)})"
                        self.selected_avg_line_norm.set_label(sel_label)
                        if hasattr(self, 'ax') and self.ax is not None and len(self.ax) > 0:
                            try:
                                ax_norm = self.ax[1, 0] if (hasattr(self.ax, 'ndim') and self.ax.ndim == 2) else self.ax[1]
                                self._spectrum_legend(ax_norm)
                            except Exception: pass
            except Exception as e:
                print(f"  [Summary] Error in Norm Avg: {e}")
            
            try:
                # 4. Update Normalized MCC Lines (MCC / MCC1 / TEY)
                for ch, line in self.mcc_lines_norm.items():
                    if line:
                        norm_mcc = mcc_summaries_raw[ch] / i0_safe
                        line.set_ydata(norm_mcc)
            except Exception as e:
                print(f"  [Summary] Error in MCC Lines: {e}")
            
            # Update Title to show active ROI for feedback
            if self.sync.use_sdd_calib:
                roi_label = f"{self.sync.energy_roi[0]:.1f}-{self.sync.energy_roi[1]:.1f} eV"
            else:
                roi_ch = self.ctx.get('channel_roi', (0, 255))
                roi_label = f"Ch{roi_ch[0]}-{roi_ch[1]}"
            i0_src = self.ctx.get('i0_source', 'mcc1')
            if self.sync.i0_calib_enabled and "Internal" not in i0_src and "Energy Shift:" not in i0_src:
                i0_src += f" (Energy Shift: {self.sync.i0_energy_shift:+.2f} eV)"
            
            s_name = (self.sync.user_metadata.get('Name') if self.sync.user_metadata else None) or self.ctx.get('sample_name') or self.ctx.get('scan_name')
            title_sdd = format_norm_title("Normalized Fluorescence\nSpectra", s_name, roi_label)
            title_mcc = format_norm_title("Normalized Scalar Spectra", s_name)
            try:
                # Handle both 1D and 2D axis arrays
                if self.ax.ndim == 2 and self.ax.shape == (2, 2):
                    self.ax[1, 0].set_title(title_sdd, fontsize=8.5, pad=5)
                    self.ax[1, 1].set_title(title_mcc, fontsize=8.5, pad=5)
                elif self.ax.ndim == 2 and self.ax.shape[0] > 2:
                    self.ax[2, 0].set_title(title_sdd, fontsize=8.5, pad=5)
                elif self.ax.ndim == 1 and self.ax.size > 2:
                    self.ax[2].set_title(title_sdd, fontsize=8.5, pad=5)
            except Exception as e:
                print(f"  [Title Update Error] {e}")

        # Completely manual scaling to ensure axes SHRINK when moving to low-signal ROIs
        for ax in self.ax.flatten():
            if not autoscale_y: continue
            
            ymax = 0.0
            ymin = 0.0
            has_data = False
            
            for line in ax.get_lines():
                ydata = line.get_ydata()
                if len(ydata) > 0:
                    ymax = max(ymax, np.nanmax(ydata))
                    ymin = min(ymin, np.nanmin(ydata))
                    has_data = True
            
            if has_data:
                pad_top = abs(ymax) * 0.15
                pad_bot = abs(ymax) * 0.05
                # For Fluorescence plots, strictly prevent negative bottom scaling UNLESS in IPFY mode
                if "Fluorescence" in (ax.get_title() or ""):
                    if getattr(self.sync, 'ipfy_mode', False):
                         ax.set_ylim(ymin - pad_bot if ymin < 0 else -1.0, ymax + pad_top if ymax > ymin else 0.0)
                    else:
                         ax.set_ylim(0, ymax + pad_top if ymax > 0 else 1.0)
                else:
                    ax.set_ylim(ymin - pad_bot if ymin < 0 else 0.0, ymax + pad_top if ymax > ymin else 1.0)
            else:
                ax.set_ylim(0, 1.0)

        # Autoscale secondary right Y-axis (External I0) if present
        if getattr(self, 'ax_raw_ext', None) is not None and autoscale_y:
            ext_lines = self.ax_raw_ext.get_lines()
            if ext_lines:
                eymax, eymin = 0.0, 0.0
                e_has = False
                for eline in ext_lines:
                    eydata = eline.get_ydata()
                    if len(eydata) > 0:
                        eymax = max(eymax, np.nanmax(eydata))
                        eymin = min(eymin, np.nanmin(eydata))
                        e_has = True
                if e_has:
                    epad_top = abs(eymax) * 0.15
                    epad_bot = abs(eymax) * 0.05
                    self.ax_raw_ext.set_ylim(eymin - epad_bot if eymin < 0 else 0.0, eymax + epad_top if eymax > 0 else 1.0)

        # Autoscale secondary right Y-axis (Normalized External I0) if present
        if getattr(self, 'ax_norm_ext', None) is not None and autoscale_y:
            ext_norm_lines = self.ax_norm_ext.get_lines()
            if ext_norm_lines:
                eymax, eymin = 0.0, 0.0
                e_has = False
                for eline in ext_norm_lines:
                    eydata = eline.get_ydata()
                    if len(eydata) > 0:
                        eymax = max(eymax, np.nanmax(eydata))
                        eymin = min(eymin, np.nanmin(eydata))
                        e_has = True
                if e_has:
                    epad_top = abs(eymax) * 0.15
                    epad_bot = abs(eymax) * 0.05
                    self.ax_norm_ext.set_ylim(eymin - epad_bot if eymin < 0 else 0.0, eymax + epad_top if eymax > 0 else 1.2)
        
        if autoscale_y:
            self._reserve_legend_space()
        self.fig.canvas.draw_idle()

    def edit_metadata_call(self, event=None):
        """Opens metadata dialog pre-filled with last/current metadata for editing."""
        default_name = self.ctx.get('sample_name') or self.ctx.get('scan_name')
        init_d = dict(self.sync.user_metadata) if self.sync.user_metadata else {"Name": default_name}
        if 'Element' not in init_d and getattr(self.sync, 'detected_element', None):
            init_d['Element'] = self.sync.detected_element
        if 'Edge' not in init_d and getattr(self.sync, 'detected_edge', None):
            init_d['Edge'] = self.sync.detected_edge
        res = safe_metadata_dialog_call(initial_data=init_d)
        if res:
            self.sync.user_metadata = res
            self.update_plots()
        return self.sync.user_metadata or {}

    def get_metadata(self):
        if self.sync.full_metadata:
            return self.edit_metadata_call()
        return {}

    def xanes_roi_string(self):
        if self.sync.use_sdd_calib:
            return f"{self.sync.energy_roi[0]:.1f}-{self.sync.energy_roi[1]:.1f}eV"
        roi_ch = self.ctx.get('channel_roi', (0, 255))
        return f"Ch{roi_ch[0]}-{roi_ch[1]}"

    def default_xanes_filename(self):
        mode_str = "Poly" if self.mode == 'poly' else "Rect"
        sample = (self.sync.user_metadata.get('Name') if self.sync.user_metadata else None) or self.ctx.get('sample_name')
        if not sample or str(sample).strip() in ('N/A', 'None', '', 'Sample'):
            sample = resolve_sample_name(self.ctx.get('save_dir'), scan_name=self.ctx.get('scan_name'))
        base = build_scan_filename_base(self.ctx['scan_name'], sample)
        return f"{base}_{mode_str}_{self.xanes_roi_string()}_summary.csv"

    def request_xanes_export(self, event=None):
        if HAS_GUI:
            return self.save_summary_csv(event)

        filename = widgets.Text(
            value=self.default_xanes_filename(), description="Filename:",
            layout=widgets.Layout(width="95%"), style={"description_width": "initial"},
        )
        status = widgets.HTML()
        save_button = widgets.Button(description="Save CSV", button_style="success")
        overwrite_button = widgets.Button(description="Overwrite CSV", button_style="danger")
        cancel_button = widgets.Button(description="Cancel")

        def destination():
            name = filename.value.strip()
            if not name or name in ('.', '..') or os.path.basename(name) != name or '/' in name or '\\' in name:
                raise ValueError("Enter a filename, without a folder path.")
            if not name.lower().endswith('.csv'):
                name += '.csv'
            return os.path.abspath(os.path.join(self.ctx['save_dir'], name))

        def update_destination(change=None):
            try:
                path = destination()
                exists = os.path.exists(path)
                status.value = (f"<b style='color:#a60;'>File already exists. Change the filename or choose Overwrite CSV:</b> "
                                f"<code>{escape(path)}</code>" if exists else
                                f"<b>Save to:</b> <code>{escape(path)}</code>")
                save_button.disabled = exists
                overwrite_button.layout.display = '' if exists else 'none'
            except ValueError as error:
                status.value = f"<b style='color:red;'>{escape(str(error))}</b>"
                save_button.disabled = True
                overwrite_button.layout.display = 'none'

        def on_save(button):
            try:
                path = destination()
            except ValueError as error:
                status.value = f"<b style='color:red;'>{escape(str(error))}</b>"
                return
            save_button.disabled = True
            overwrite_button.disabled = True
            try:
                saved = self.save_summary_csv(None, output_path=path, overwrite=button is overwrite_button)
                if saved:
                    self.xanes_export_panel.children = (
                        widgets.HTML(f"<b style='color:green;'>XANES CSV saved:</b> <code>{escape(saved)}</code>"),
                    )
                else:
                    error = self.sync.status_widget.value if self.sync.status_widget else "See notebook output."
                    update_destination()
                    status.value = f"<b style='color:red;'>Export failed: {escape(error)}</b><br>{status.value}"
            finally:
                overwrite_button.disabled = False

        def on_cancel(button):
            self.xanes_export_panel.children = (widgets.HTML("XANES export cancelled. No file saved."),)
            if self.sync.status_widget:
                self.sync.status_widget.value = "XANES export cancelled. No file saved."

        filename.observe(update_destination, names='value')
        save_button.on_click(on_save)
        overwrite_button.on_click(on_save)
        cancel_button.on_click(on_cancel)
        update_destination()
        self.xanes_export_panel.children = (widgets.VBox([
            widgets.HTML("<b>Save XANES spectra</b><br>Edit the filename before saving."),
            filename, status, widgets.HBox([save_button, overwrite_button, cancel_button]),
        ], layout=widgets.Layout(border="1px solid #ccc", padding="10px")),)
        if self.sync.status_widget:
            self.sync.status_widget.value = "Choose a filename for the XANES CSV below."

    def save_summary_csv(self, event, output_path=None, overwrite=False):
        console_log("\n[BUTTON CLICK] 'Save XANES Spectra' clicked!")
        try:
            roi, poly, mode = self.current_roi, self.current_poly, self.mode
            current_summary = {det: [] for det in self.ctx['detector_names']}
            current_mcc = {f'mcc{ch}': [] for ch in (self.ctx['mcc_channels'] or [])}
            mask = get_dynamic_mask(self.ctx['x_coords'], self.ctx['y_coords'], self.ctx['x_trim'], self.ctx['y_trim'], roi=roi, poly=poly if mode=='poly' else None)

            roi_ch = self.ctx.get('channel_roi', (0, 255))
            console_log(f"  Exporting {mode} ROI summary...")
            console_log(f"  -> Active Channel ROI: {roi_ch[0]} - {roi_ch[1]}")
            # 1. SDD Summaries
            for det in self.ctx['detector_names']:
                # Re-sum from the LIVE stack_maps (updated during ROI drag)
                totals, counts = _present_sum_and_count(self.ctx['stack_maps'][det][:, mask], axis=1)
                current_summary[det] = np.where(counts > 0, totals, np.nan)
            
            # 2. MCC Summaries
            if self.ctx['mcc_channels']:
                for ch in self.ctx['mcc_channels']:
                    mcc_key = f'mcc{ch}'
                    if mcc_key in self.ctx['mcc_maps']:
                        mcc_array = self.ctx['mcc_maps'][mcc_key]
                        current_mcc[mcc_key] = (_present_mean(mcc_array[:, mask], axis=1) if np.any(mask)
                                                else np.zeros(mcc_array.shape[0]))
                    else:
                        current_mcc[mcc_key] = [0.0] * len(self.sync.all_energies)
            
            # 3. I0 Normalization Handling
            if self.ctx.get('ext_i0_values') is not None:
                i0_values = np.abs(self.ctx['ext_i0_values'].copy())
                src = self.ctx.get('i0_source', '')
                i0_source = src if src.startswith("Internal") else f"External: {src}"
            else:
                mcc1_key = 'mcc1'
                if mcc1_key in current_mcc and np.any(current_mcc[mcc1_key]):
                    i0_values = np.abs(np.array(current_mcc[mcc1_key]).copy())
                    i0_source = "Internal: Au Mesh I0 (mcc1)"
                else:
                    i0_values = np.ones(len(self.sync.all_energies))
                    i0_source = "None (Raw Only)"
            
            # Prepare Normalized Data
            i0_safe = np.where(np.isfinite(i0_values) & (i0_values > 0), i0_values, np.nan)
            if np.any(~np.isfinite(i0_safe)):
                console_log("  [Warning] Invalid or missing I0 values are exported as NaN, not normalized data.")
            ipfy_active = getattr(self.sync, 'ipfy_mode', False)
            
            raw_summary = {det: current_summary[det] for det in self.ctx['detector_names']}
            normalized_summary = {}
            ipfy_offsets = {}
            
            for det in self.ctx['detector_names']:
                norm_raw = raw_summary[det] / i0_safe
                if ipfy_active:
                    inv_norm = -norm_raw
                    finite = inv_norm[np.isfinite(inv_norm)]
                    offset = float(np.abs(np.min(finite)) + 500) if finite.size else 0.0
                    normalized_summary[det] = inv_norm + offset
                    ipfy_offsets[det] = offset
                else:
                    normalized_summary[det] = norm_raw

            selected_dets = getattr(self.sync, 'selected_detectors', list(self.ctx['detector_names']))
            if not selected_dets:
                selected_dets = list(self.ctx['detector_names'])
            excluded_dets = [d for d in self.ctx['detector_names'] if d not in selected_dets]

            if self.ctx['detector_names'] and normalized_summary:
                norm_avg = _present_mean(np.asarray([normalized_summary[det] for det in self.ctx['detector_names']]), axis=0)
                norm_sel_list = [normalized_summary[det] for det in selected_dets if det in normalized_summary]
                norm_avg_sel = _present_mean(np.asarray(norm_sel_list), axis=0) if norm_sel_list else norm_avg

                raw_avg = _present_mean(np.asarray([current_summary[det] for det in self.ctx['detector_names']]), axis=0)
                raw_sel_list = [current_summary[det] for det in selected_dets if det in current_summary]
                raw_avg_sel = _present_mean(np.asarray(raw_sel_list), axis=0) if raw_sel_list else raw_avg
            else:
                norm_avg = np.zeros(len(self.sync.all_energies))
                norm_avg_sel = np.zeros(len(self.sync.all_energies))
                raw_avg = np.zeros(len(self.sync.all_energies))
                raw_avg_sel = np.zeros(len(self.sync.all_energies))

            # Prepare Normalized MCC Data
            normalized_mcc = {}
            for mcc_key, data in current_mcc.items():
                if len(data) > 0:
                    normalized_mcc[mcc_key] = np.array(data) / i0_safe
                else:
                    normalized_mcc[mcc_key] = np.zeros(len(self.sync.all_energies))

            mode_str = "Poly" if mode=='poly' else "Rect"
            roi_str = self.xanes_roi_string()
            default_name = self.default_xanes_filename()
            
            if output_path is not None:
                save_path = output_path
            elif event is not None:
                os.makedirs(self.ctx['save_dir'], exist_ok=True)
                console_log(f"  Calling safe_filedialog_call: default={default_name}")
                func_save = getattr(filedialog, 'asksaveasfilename', 'asksaveasfilename') if filedialog else 'asksaveasfilename'
                save_path = safe_filedialog_call(
                    func_save,
                    title=f"Save {mode_str} XANES Spectra",
                    initialdir=self.ctx['save_dir'],
                    initialfile=default_name,
                    defaultextension=".csv",
                    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
                )
                console_log(f"  safe_filedialog_call returned: {save_path}")
            else:
                save_path = get_safe_save_path(self.ctx['save_dir'], default_name)
            
            if not save_path:
                if self.sync.status_widget:
                    self.sync.status_widget.value = "XANES export cancelled. No file saved."
                return None
            
            if save_path:
                os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                meta = self.get_metadata()
                rows = []
                if self.sync.full_metadata:
                    rows += [
                        f"# Name: {meta.get('Name', 'N/A')}",
                        f"# Formula: {meta.get('Formula', 'N/A')}",
                        f"# Authors: {meta.get('Authors', 'N/A')}",
                        f"# Affiliation: {meta.get('Affiliation', 'N/A')}",
                        f"# Facility: Canadian Light Source (CLS)",
                        f"# Beamline: Spherical Grating Monochromator (SGM) (11ID-1)",
                        f"# Mono: Spherical Grating Monochromator",
                        f"# Website: https://sgm.lightsource.ca",
                        f"# Element: {meta.get('Element') if meta.get('Element') and meta.get('Element') != 'N/A' else getattr(self.sync, 'detected_element', 'N/A')}",
                        f"# Edge: {meta.get('Edge') if meta.get('Edge') and meta.get('Edge') != 'N/A' else getattr(self.sync, 'detected_edge', 'N/A')}",
                        f"# Preparation Method: {meta.get('Prep', 'N/A')}",
                        f"# Calibrated To: {meta.get('Calib', 'N/A')}",
                        f"# Calibration Reference: {meta.get('CalibRef', 'N/A')}",
                        f"# Temperature: {meta.get('Temp', 'N/A')}",
                        f"# Scan Mode: {meta.get('Mode', 'N/A')}",
                        f"# Chamber Conditions: {meta.get('Chamber', 'N/A')}",
                        f"# Spot Size: {meta.get('SpotSize', meta.get('Spot Size', 'N/A'))}",
                        f"# Comments: {meta.get('Comments', 'N/A')}",
                        "#"
                    ]
                
                if self.sync.use_sdd_calib:
                    calib_info = sdd_calib.load_calibration()
                    meta_calib = calib_info.get("_metadata", {}) if calib_info else {}
                    scan_used = meta_calib.get("scan_used", "N/A")
                    edges_used = meta_calib.get("edges_used", "N/A")
                    if isinstance(edges_used, list):
                        edges_used = ", ".join(edges_used)
                    calib_date = meta_calib.get("last_updated", "N/A")
                    calib_file = os.path.basename(getattr(sdd_calib, 'CALIBRATION_FILE', 'sdd_calibration.json'))

                    calib_meta_rows = [
                        "# SDD Calibration: Active",
                        f"# SDD Calibration File: {calib_file}",
                        f"# SDD Calibration Scan Used: {scan_used}",
                        f"# SDD Calibration Edges Used: {edges_used}",
                    ]
                    if calib_date and calib_date != "N/A":
                        calib_meta_rows.append(f"# SDD Calibration Date: {calib_date}")
                    
                    calib_params = []
                    for det in self.ctx['detector_names']:
                        if det in calib_info and isinstance(calib_info[det], dict):
                            g = calib_info[det].get('gain', 1.0)
                            o = calib_info[det].get('offset', 0.0)
                            calib_params.append(f"{det}: Gain={g:.4f}, Offset={o:.4f} eV")
                    if calib_params:
                        calib_meta_rows.append(f"# SDD Calibration Parameters: {'; '.join(calib_params)}")
                else:
                    calib_meta_rows = [
                        "# SDD Calibration: Disabled"
                    ]

                sel_str = "+".join(selected_dets) if selected_dets else "None"
                excl_str = "+".join(excluded_dets) if excluded_dets else "None"

                rows += [
                    f"# Scan Name: {self.ctx['scan_name']}",
                    f"# Scan Type: {self.ctx['path_pack'].get('scan_type', 'N/A')}",
                    f"# Project: {self.ctx['project_name']}",
                    f"# Date: {self.ctx['path_pack'].get('date', 'N/A')}",
                    f"# Number of Images: {len(self.sync.all_energies)}",
                    f"# Energy Regions: {self.ctx['path_pack'].get('Energy Regions', 'N/A')}",
                    f"# Grid Dimensions: {self.ctx['path_pack'].get('nx', 'N/A')} x {self.ctx['path_pack'].get('ny', 'N/A')} ({len(self.ctx['x_coords'])} points)",
                    f"# Pixel Size: {self.ctx['path_pack'].get('pixel_size', 'N/A')}",
                    f"# Coordinates: {self.ctx['path_pack'].get('coordinates', 'N/A')}",
                    f"# Grating: {self.ctx['path_pack'].get('grating', 'N/A')}",
                    f"# Harmonic: {self.ctx['path_pack'].get('harmonic', 'N/A')}",
                    f"# Strip: {self.ctx['path_pack'].get('strip', 'N/A')}",
                    f"# Polarization: {self.ctx['path_pack'].get('polarization', 'N/A')}",
                    f"# Exit Slit Gap: {format_num_val(self.ctx['path_pack'].get('exit_slit_gap'))}",
                    f"# XPS Z: {format_num_val(self.ctx['path_pack'].get('xps_z'))}",
                ]
                t_per_img = self.ctx['path_pack'].get('time_per_map') or self.ctx['path_pack'].get('time_per_image')
                if t_per_img and str(t_per_img).strip() not in ('N/A', 'None', ''):
                    rows.append(f"# Time Per Image: {t_per_img}")
                rows += [
                    f"# ROI Selection: {mode_str}",
                    f"# {'Energy ROI' if self.sync.use_sdd_calib else 'Channels'}: {roi_str}",
                ]
                auto_roi_meta = getattr(self.sync, 'auto_element_roi_info', None) or self.ctx.get('path_pack', {}).get('auto_element_roi_info', None)
                rows += format_auto_element_roi_metadata(
                    auto_roi_meta, 
                    fallback_element=getattr(self.sync, 'detected_element', None),
                    fallback_edge=getattr(self.sync, 'detected_edge', None),
                    fallback_n_sigma=getattr(self.sync, 'n_sigma', 2.0)
                )
                rows += [
                    f"# Normalization: {i0_source}",
                ]
                const_offset_meta = self.ctx.get('i0_const_offset', 0.0)
                const_op_meta = self.ctx.get('i0_const_op', 'Add')
                if const_offset_meta != 0.0:
                    if const_op_meta == "Multiply":
                        rows.append(f"# I0 Constant Modification: Multiply by {const_offset_meta:.4g} (Formula: I0_modified = I0_original * {const_offset_meta:.4g})")
                        console_log(f"  [METADATA] I0 was modified by multiplying by constant: {const_offset_meta:.4g}")
                    elif const_op_meta == "Divide":
                        rows.append(f"# I0 Constant Modification: Divide by {const_offset_meta:.4g} (Formula: I0_modified = I0_original / {const_offset_meta:.4g})")
                        console_log(f"  [METADATA] I0 was modified by dividing by constant: {const_offset_meta:.4g}")
                    else:
                        rows.append(f"# I0 Constant Offset: {const_offset_meta:+.4g} (I0 modified by adding constant {const_offset_meta:+.4g})")
                        console_log(f"  [METADATA] I0 was modified by adding constant: {const_offset_meta:+.4g}")
                sdd_pos_str = "; ".join([get_sdd_label(d, self.ctx) for d in self.ctx['detector_names']])
                rows += calib_meta_rows
                rows += [
                    f"# SDD Detector Positions: {sdd_pos_str}",
                    f"# Active SDD Selection for Selected Average: {sel_str}",
                    f"# Excluded SDD Detectors: {excl_str}",
                ]
                
                if ipfy_active:
                    offsets_str = ", ".join([f"{det}: +{ipfy_offsets.get(det, 0.0):.2f}" for det in self.ctx['detector_names']])
                    rows += [
                        f"# IPFY Mode: Active",
                        f"# IPFY Math Operation: Normalized_IPFY_SDD = (-1 * (RAW / I0)) + Offset",
                        f"# IPFY Baseline Formula: Offset = abs(min(-1 * (RAW / I0))) + 500",
                        f"# IPFY Detector Offsets: {offsets_str}",
                    ]
                else:
                    rows.append("# IPFY Mode: Disabled")

                rows.append("#")
                
                rows.append("# Column 1: Calibrated Energy (eV)")
                rows.append("# Column 2: Original Energy (eV)")
                c_idx = 3
                # List Raw Columns
                for det in self.ctx['detector_names']:
                    label = get_sdd_label(det, self.ctx)
                    rows.append(f"# Column {c_idx}: RAW_{label}"); c_idx += 1
                rows.append(f"# Column {c_idx}: RAW_Average_SDD (All)"); c_idx += 1
                rows.append(f"# Column {c_idx}: RAW_Selected_Average_SDD ({sel_str})"); c_idx += 1
                
                # List Normalized Columns
                for det in self.ctx['detector_names']:
                    label = get_sdd_label(det, self.ctx)
                    if ipfy_active:
                        off_val = ipfy_offsets.get(det, 0.0)
                        rows.append(f"# Column {c_idx}: NORM_IPFY_{label} (Inverted: -1*(RAW/{i0_source}) + {off_val:.2f})"); c_idx += 1
                    else:
                        rows.append(f"# Column {c_idx}: NORM_{label} (by {i0_source})"); c_idx += 1
                
                if ipfy_active:
                    rows.append(f"# Column {c_idx}: NORM_IPFY_Average_SDD (All)"); c_idx += 1
                    rows.append(f"# Column {c_idx}: NORM_IPFY_Selected_Average_SDD ({sel_str})"); c_idx += 1
                else:
                    rows.append(f"# Column {c_idx}: NORM_Average_SDD (All)"); c_idx += 1
                    rows.append(f"# Column {c_idx}: NORM_Selected_Average_SDD ({sel_str})"); c_idx += 1
                
                is_ext_i0 = (self.ctx.get('ext_i0_values') is not None and "Internal" not in self.ctx.get('i0_source', ''))
                if is_ext_i0:
                    ext_i0_vals = self.ctx['ext_i0_values']

                if self.ctx['mcc_channels']:
                    for ch in self.ctx['mcc_channels']:
                        label = MCC_NAMES.get(ch, f"mcc{ch}")
                        if is_ext_i0 and ch == 1:
                            rows.append(f"# Column {c_idx}: RAW_Scan Au Mesh (mcc1)"); c_idx += 1
                            rows.append(f"# Column {c_idx}: RAW_External_I0 (from {i0_source})"); c_idx += 1
                        else:
                            rows.append(f"# Column {c_idx}: RAW_{label}"); c_idx += 1
                    for ch in self.ctx['mcc_channels']:
                        label = MCC_NAMES.get(ch, f"mcc{ch}")
                        if is_ext_i0 and ch == 1:
                            rows.append(f"# Column {c_idx}: NORM_Scan Mesh (mcc1) / External I0"); c_idx += 1
                        else:
                            rows.append(f"# Column {c_idx}: NORM_{label} (by {i0_source})"); c_idx += 1
                    if is_ext_i0:
                        rows.append(f"# Column {c_idx}: NORM_External_I0 (=1.0)"); c_idx += 1
                elif is_ext_i0:
                    rows.append(f"# Column {c_idx}: RAW_External_I0 (from {i0_source})"); c_idx += 1
                    rows.append(f"# Column {c_idx}: NORM_External_I0 (=1.0)"); c_idx += 1

                rows.append("#")
                for i, energy in enumerate(self.sync.all_energies):
                    row_data = [f"{self.ctx['calibrated_energies'][i]:.2f}", f"{energy:.2f}"]
                    # Raw Columns
                    for det in self.ctx['detector_names']: row_data.append(f"{current_summary[det][i]:.2f}")
                    row_data.append(f"{raw_avg[i]:.2f}")
                    row_data.append(f"{raw_avg_sel[i]:.2f}")
                    # Normalized Columns
                    for det in self.ctx['detector_names']: row_data.append(f"{normalized_summary[det][i]:.6f}")
                    row_data.append(f"{norm_avg[i]:.6f}")
                    row_data.append(f"{norm_avg_sel[i]:.6f}")
                    # MCC Columns
                    if self.ctx['mcc_channels']:
                        for ch in self.ctx['mcc_channels']:
                            row_data.append(f"{current_mcc[f'mcc{ch}'][i]:.6f}")
                            if ch == 1 and is_ext_i0:
                                row_data.append(f"{ext_i0_vals[i]:.6f}")
                        for ch in self.ctx['mcc_channels']: row_data.append(f"{normalized_mcc[f'mcc{ch}'][i]:.6f}")
                        if is_ext_i0:
                            row_data.append("1.000000" if np.isfinite(i0_safe[i]) else "nan")
                    elif is_ext_i0:
                        row_data.append(f"{ext_i0_vals[i]:.6f}")
                        row_data.append("1.000000" if np.isfinite(i0_safe[i]) else "nan")
                    rows.append(",".join(row_data))
                console_log(f"  Writing {len(rows)} rows to CSV...")
                save_csv_idl(save_path, rows, exclusive=output_path is not None and not overwrite)
                try:
                    from analyze_sgm_bsky_data import save_last_dir
                    save_last_dir(os.path.dirname(os.path.abspath(save_path)))
                except Exception:
                    pass
                if self.sync.status_widget:
                    self.sync.status_widget.value = f"✓ XANES CSV SAVED: {os.path.abspath(save_path)}"
                print(f"\n=======================================================\n[SUCCESS] XANES spectra saved to:\n  {save_path}\n=======================================================\n", flush=True)
                root_msg = get_tk_root()
                if root_msg:
                    root_msg.attributes("-topmost", True)
                safe_messagebox_showinfo("Save Successful", f"Exported {mode_str} XANES spectra to:\n{save_path}", parent=root_msg)
                console_log("  Save summary CSV complete!")
                return os.path.abspath(save_path)
        except Exception as e:
            console_log(f"[ERROR] Exception in save_summary_csv: {e}")
            if self.sync.status_widget:
                self.sync.status_widget.value = f"XANES CSV export failed: {e}"
            import traceback
            traceback.print_exc(file=sys.stderr)
            try:
                sys.__stderr__.write(traceback.format_exc() + "\n")
                sys.__stderr__.flush()
            except:
                pass

    def save_consolidated_xrd_spectrum(self, event):
        console_log("\n[BUTTON CLICK] 'Save XRD Spectra' clicked!")
        try:
            roi, poly, mode = self.sync.current_roi, self.sync.current_poly, self.sync.mode
            consolidated_specs = {det: np.zeros(256, dtype=np.float64) for det in self.ctx['detector_names']}
            
            console_log(f"  Integrating Consolidated XRD (Mode: {mode})...")
            for i, energy in enumerate(self.sync.all_energies):
                if (i+1) % 50 == 0 or (i+1) == len(self.sync.all_energies):
                    console_log(f"    Energy step {i+1}/{len(self.sync.all_energies)} ({energy:.2f} eV)...")
                
                for det in self.ctx['detector_names']:
                    p = self.ctx['path_pack']['sdd_files'][det].get(energy)
                    if not p:
                         for k in self.ctx['path_pack']['sdd_files'][det].keys():
                             if abs(k - energy) < 0.001:
                                 p = self.ctx['path_pack']['sdd_files'][det][k]; break
                    if not p or not sdd_source_exists(p): continue
                    try:
                        s2d = read_sdd_source(p)[:self.ctx['x_coords'].size]
                        num_s = len(s2d)
                        if self.ctx['roll_shift'] != 0: s2d = np.roll(s2d, shift=self.ctx['roll_shift'], axis=0)
                        m = get_dynamic_mask(self.ctx['x_coords'][:num_s], self.ctx['y_coords'][:num_s], self.ctx['x_trim'], self.ctx['y_trim'], roi=roi, poly=poly if mode=='poly' else None)
                        if np.any(m): consolidated_specs[det] += np.sum(s2d[m], axis=0)
                    except: continue

            roi_ch = self.ctx.get('channel_roi', (0, 255))
            roi_ch_str = f"Ch{roi_ch[0]}-{roi_ch[1]}"
            if self.sync.use_sdd_calib:
                roi_str = f"{self.sync.energy_roi[0]:.1f}-{self.sync.energy_roi[1]:.1f}eV"
                sdd_roi_str = f"# SDD ROI Energy: {self.sync.energy_roi[0]:.1f}-{self.sync.energy_roi[1]:.1f} eV ({roi_ch_str})"
            else:
                roi_str = roi_ch_str
                sdd_roi_str = f"# SDD ROI Channels: {roi_ch_str}"
            mode_str = "Poly" if mode=='poly' else "Rect"
            sample_for_name = (self.sync.user_metadata.get('Name') if self.sync.user_metadata else None) or self.ctx.get('sample_name')
            if not sample_for_name or str(sample_for_name).strip() in ('N/A', 'None', '', 'Sample'):
                sample_for_name = resolve_sample_name(self.ctx.get('save_dir'), scan_name=self.ctx.get('scan_name'))
            base_filename = build_scan_filename_base(self.ctx['scan_name'], sample_for_name)
            default_name = f"{base_filename}_Consolidated_{mode_str}_ROI_{roi_str}_XRF.csv"
            
            # Determine calibration parameters for energy axis
            if self.sync.use_sdd_calib:
                calib_data = self.sync.sdd_calib_data if hasattr(self.sync, 'sdd_calib_data') and self.sync.sdd_calib_data else sdd_calib.load_calibration()
                ref_det = 'sdd3' if 'sdd3' in calib_data else ('sdd1' if 'sdd1' in calib_data else (next((k for k in calib_data.keys() if k != '_metadata'), None) if calib_data else None))
                if ref_det and ref_det in calib_data:
                    ref_gain = calib_data[ref_det].get('gain', 1.0)
                    ref_offset = calib_data[ref_det].get('offset', 0.0)
                else:
                    ref_gain, ref_offset = 10.0, 0.0
            else:
                ref_gain, ref_offset = 10.0, 0.0

            os.makedirs(self.ctx['save_dir'], exist_ok=True)
            console_log(f"  Calling safe_filedialog_call: default={default_name}")
            func_xrd = getattr(filedialog, 'asksaveasfilename', 'asksaveasfilename') if filedialog else 'asksaveasfilename'
            save_path = safe_filedialog_call(
                func_xrd,
                title=f"Save Consolidated {mode_str} XRD Spectra",
                initialdir=self.ctx['save_dir'],
                initialfile=default_name,
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            console_log(f"  safe_filedialog_call returned: {save_path}")
            
            if not save_path:
                save_path = get_safe_save_path(self.ctx['save_dir'], default_name)
                console_log(f"  [Fallback] Saving directly to safe path: {save_path}")
            
            if save_path:
                os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                meta = self.get_metadata()
                rows = []
                if self.sync.full_metadata:
                    rows += [
                        f"# Name: {meta.get('Name', 'N/A')}",
                        f"# Formula: {meta.get('Formula', 'N/A')}",
                        f"# Authors: {meta.get('Authors', 'N/A')}",
                        f"# Affiliation: {meta.get('Affiliation', 'N/A')}",
                        f"# Facility: Canadian Light Source (CLS)",
                        f"# Beamline: Spherical Grating Monochromator (SGM) (11ID-1)",
                        f"# Mono: Spherical Grating Monochromator",
                        f"# Website: https://sgm.lightsource.ca",
                        f"# Element: {meta.get('Element') if meta.get('Element') and meta.get('Element') != 'N/A' else getattr(self.sync, 'detected_element', 'N/A')}",
                        f"# Edge: {meta.get('Edge') if meta.get('Edge') and meta.get('Edge') != 'N/A' else getattr(self.sync, 'detected_edge', 'N/A')}",
                        f"# Preparation Method: {meta.get('Prep', 'N/A')}",
                        f"# Calibrated To: {meta.get('Calib', 'N/A')}",
                        f"# Calibration Reference: {meta.get('CalibRef', 'N/A')}",
                        f"# Temperature: {meta.get('Temp', 'N/A')}",
                        f"# Scan Mode: {meta.get('Mode', 'N/A')}",
                        f"# Chamber Conditions: {meta.get('Chamber', 'N/A')}",
                        f"# Spot Size: {meta.get('SpotSize', meta.get('Spot Size', 'N/A'))}",
                        f"# Comments: {meta.get('Comments', 'N/A')}",
                        "#"
                    ]
                
                rows += [
                    f"# Scan Name: {self.ctx['scan_name']}",
                    f"# Scan Type: {self.ctx['path_pack'].get('scan_type', 'N/A')}",
                    f"# Project: {self.ctx['project_name']}",
                    f"# Date: {self.ctx['path_pack'].get('date', 'N/A')}",
                    f"# Number of Images: {len(self.sync.all_energies)}",
                    f"# Energy Regions: {self.ctx['path_pack'].get('Energy Regions', 'N/A')}",
                    f"# Grid Dimensions: {self.ctx['path_pack'].get('nx', 'N/A')} x {self.ctx['path_pack'].get('ny', 'N/A')} ({len(self.ctx['x_coords'])} points)",
                    f"# Pixel Size: {self.ctx['path_pack'].get('pixel_size', 'N/A')}",
                    f"# Coordinates: {self.ctx['path_pack'].get('coordinates', 'N/A')}",
                    f"# Grating: {self.ctx['path_pack'].get('grating', 'N/A')}",
                    f"# Harmonic: {self.ctx['path_pack'].get('harmonic', 'N/A')}",
                    f"# Strip: {self.ctx['path_pack'].get('strip', 'N/A')}",
                    f"# Polarization: {self.ctx['path_pack'].get('polarization', 'N/A')}",
                    f"# Exit Slit Gap: {format_num_val(self.ctx['path_pack'].get('exit_slit_gap'))}",
                    f"# XPS Z: {format_num_val(self.ctx['path_pack'].get('xps_z'))}",
                ]
                t_per_img = self.ctx['path_pack'].get('time_per_map') or self.ctx['path_pack'].get('time_per_image')
                if t_per_img and str(t_per_img).strip() not in ('N/A', 'None', ''):
                    rows.append(f"# Time Per Image: {t_per_img}")
                selected_dets = getattr(self.sync, 'selected_detectors', list(self.ctx['detector_names']))
                if not selected_dets:
                    selected_dets = list(self.ctx['detector_names'])
                excluded_dets = [d for d in self.ctx['detector_names'] if d not in selected_dets]
                sel_str = "+".join(selected_dets) if selected_dets else "None"
                excl_str = "+".join(excluded_dets) if excluded_dets else "None"

                if self.sync.use_sdd_calib:
                    calib_info = sdd_calib.load_calibration()
                    meta_calib = calib_info.get("_metadata", {}) if calib_info else {}
                    scan_used = meta_calib.get("scan_used", "N/A")
                    edges_used = meta_calib.get("edges_used", "N/A")
                    if isinstance(edges_used, list):
                        edges_used = ", ".join(edges_used)
                    calib_date = meta_calib.get("last_updated", "N/A")
                    calib_file = os.path.basename(getattr(sdd_calib, 'CALIBRATION_FILE', 'sdd_calibration.json'))

                    calib_meta_rows = [
                        "# SDD Calibration: Active",
                        f"# SDD Calibration File: {calib_file}",
                        f"# SDD Calibration Scan Used: {scan_used}",
                        f"# SDD Calibration Edges Used: {edges_used}",
                    ]
                    if calib_date and calib_date != "N/A":
                        calib_meta_rows.append(f"# SDD Calibration Date: {calib_date}")
                    
                    calib_params = []
                    for det in self.ctx['detector_names']:
                        if det in calib_info and isinstance(calib_info[det], dict):
                            g = calib_info[det].get('gain', 1.0)
                            o = calib_info[det].get('offset', 0.0)
                            calib_params.append(f"{det}: Gain={g:.4f}, Offset={o:.4f} eV")
                    if calib_params:
                        calib_meta_rows.append(f"# SDD Calibration Parameters: {'; '.join(calib_params)}")
                else:
                    calib_meta_rows = [
                        "# SDD Calibration: Disabled"
                    ]

                rows += [
                    f"# ROI Selection: {mode_str}",
                    sdd_roi_str,
                ]
                auto_roi_meta = getattr(self.sync, 'auto_element_roi_info', None) or self.ctx.get('path_pack', {}).get('auto_element_roi_info', None)
                rows += format_auto_element_roi_metadata(
                    auto_roi_meta, 
                    fallback_element=getattr(self.sync, 'detected_element', None),
                    fallback_edge=getattr(self.sync, 'detected_edge', None),
                    fallback_n_sigma=getattr(self.sync, 'n_sigma', 2.0)
                )
                rows += [
                    f"# Image Energy: {self.sync.all_energies[self.sync.energy_idx]:.2f} eV",
                    f"# Selection Coordinates: {roi if mode=='rect' else poly}",
                ]
                sdd_pos_str = "; ".join([get_sdd_label(d, self.ctx) for d in self.ctx['detector_names']])
                rows += calib_meta_rows
                rows += [
                    f"# SDD Detector Positions: {sdd_pos_str}",
                    f"# Active SDD Selection for Selected Average: {sel_str}",
                    f"# Excluded SDD Detectors: {excl_str}",
                    "#"
                ]
                rows.append("#")
                rows.append("# Column 1: Calibrated Energy (eV)")
                rows.append("# Column 2: Channel")
                c_idx = 3
                for det in self.ctx['detector_names']:
                    label = get_sdd_label(det, self.ctx)
                    rows.append(f"# Column {c_idx}: {label}"); c_idx += 1
                rows.append(f"# Column {c_idx}: Average_SDD (All)"); c_idx += 1
                rows.append(f"# Column {c_idx}: Selected_Average_SDD ({sel_str})"); c_idx += 1
                rows.append("#")
                
                header_cols = ["Energy_eV", "Channel"] + list(self.ctx['detector_names']) + ["Average_SDD", "Selected_Average_SDD"]
                rows.append(",".join(header_cols))
                
                for i in range(256):
                    e_val = sdd_calib.channel_to_energy(i, ref_gain, ref_offset)
                    det_counts = [consolidated_specs[det][i] for det in self.ctx['detector_names']]
                    avg_count = np.mean(det_counts) if det_counts else 0.0
                    sel_counts = [consolidated_specs[det][i] for det in selected_dets if det in consolidated_specs]
                    sel_avg_count = np.mean(sel_counts) if sel_counts else avg_count

                    row_data = [f"{e_val:.2f}", str(i)]
                    for count in det_counts:
                        row_data.append(f"{count:.2f}")
                    row_data.append(f"{avg_count:.2f}")
                    row_data.append(f"{sel_avg_count:.2f}")
                    rows.append(",".join(row_data))
                console_log(f"  Writing XRD spectra to {save_path}...")
                save_csv_idl(save_path, rows)
                if self.sync.status_widget:
                    self.sync.status_widget.value = f"✓ XRD CSV SAVED: {os.path.basename(save_path)}"
                print(f"\n=======================================================\n✓ [SUCCESS] XRD spectra saved to:\n  {save_path}\n=======================================================\n", flush=True)
                root_msg = get_tk_root()
                if root_msg:
                    root_msg.attributes("-topmost", True)
                safe_messagebox_showinfo("Save Successful", f"Exported Consolidated {mode_str} ROI XRF to:\n{save_path}", parent=root_msg)
                console_log("  Save consolidated XRD spectrum complete!")
        except Exception as e:
            console_log(f"[ERROR] Exception in save_consolidated_xrd_spectrum: {e}")
            import traceback
            traceback.print_exc(file=sys.stderr)
            try:
                sys.__stderr__.write(traceback.format_exc() + "\n")
                sys.__stderr__.flush()
            except:
                pass

    def default_image_export_directory(self):
        base = resolve_preprocessed_save_dir(self.ctx['save_dir'])
        scan = re.sub(r'[^\w.-]', '_', str(self.ctx['scan_name'])).strip('._')
        if not scan:
            raise ValueError("A scan name is required to name the image export folder.")
        if os.path.basename(base) != scan:
            base = os.path.join(base, scan)
        return os.path.join(base, "Images")

    def request_image_export(self, event=None):
        if HAS_GUI:
            return self.save_all_images(event)

        path_box = widgets.Text(
            value=self.default_image_export_directory(), description="Save folder:",
            continuous_update=False, layout=widgets.Layout(width="95%"),
            style={"description_width": "initial"}
        )
        status = widgets.HTML()
        btn_save = widgets.Button(description="Save Images", button_style="success")
        btn_cancel = widgets.Button(description="Cancel")

        def destination():
            if not path_box.value.strip():
                raise ValueError("Enter an image export folder.")
            return resolve_preprocessed_save_dir(
                os.path.abspath(os.path.expanduser(path_box.value.strip()))
            )

        def update_destination(change=None):
            try:
                status.value = f"<b>Save images to:</b> <code>{escape(destination())}</code>"
                btn_save.disabled = False
            except ValueError as error:
                status.value = f"<b style='color:red;'>{escape(str(error))}</b>"
                btn_save.disabled = True

        def on_save(button):
            try:
                output_dir = destination()
            except ValueError as error:
                status.value = f"<b style='color:red;'>{escape(str(error))}</b>"
                return
            btn_save.disabled = True
            try:
                result = self.save_all_images(output_dir=output_dir)
                if result is None or result:
                    self.image_export_panel.children = ()
                else:
                    status.value = "<b style='color:red;'>Export failed. See the export status and notebook output.</b>"
            finally:
                btn_save.disabled = False

        def on_cancel(button):
            self.image_export_panel.children = ()
            if self.sync.status_widget:
                self.sync.status_widget.value = "Image export cancelled. No files written."

        path_box.observe(update_destination, names="value")
        btn_save.on_click(on_save)
        btn_cancel.on_click(on_cancel)
        update_destination()
        self.image_export_panel.children = (widgets.VBox([
            widgets.HTML("<b>Choose an image export folder</b><br>Edit the path or folder name below. Missing folders are created only when you save."),
            path_box, status, widgets.HBox([btn_save, btn_cancel])
        ], layout=widgets.Layout(border="1px solid #ccc", padding="10px")),)

    def save_all_images(self, event=None, output_dir=None):
        console_log("\n[BUTTON CLICK] 'Save All Images' clicked!")
        try:
            total = len(self.sync.dashboards)
            if len(self.sync.all_energies) > 1 and any(not d.name.startswith('mcc') for d in self.sync.dashboards):
                _check_average_map_roi(self.sync, self.ctx)
            if output_dir is not None:
                if not str(output_dir).strip():
                    raise ValueError("Enter an image export folder.")
                target_dir = os.path.abspath(os.path.expanduser(output_dir))
            elif not HAS_GUI:
                target_dir = self.default_image_export_directory()
            else:
                target_dir = os.path.join(self.ctx['save_dir'], "Images")
            if not HAS_GUI:
                target_dir = resolve_preprocessed_save_dir(target_dir)
            os.makedirs(target_dir, exist_ok=True)
            save_dir_abs = os.path.abspath(target_dir)

            filenames = [
                filename
                for d in self.sync.dashboards
                for filename in _image_export_names(
                    self.ctx['scan_name'], d.name, d.rep_e, len(self.sync.all_energies) > 1,
                    self.sync, self.ctx
                )
            ]
            def conflicts(suffix):
                return any(os.path.exists(_image_export_path(target_dir, name, suffix))
                           for name in filenames)

            suffix = ""
            if conflicts(suffix):
                if HAS_GUI:
                    suffix = show_custom_dialog(
                        "Files Exist",
                        "Some images in this set already exist.\n\n"
                        "Enter a suffix to append to all image names, leave blank to overwrite "
                        "the set, or cancel to save nothing.",
                        dialog_type="askstring"
                    )
                    if suffix is None:
                        if self.sync.status_widget:
                            self.sync.status_widget.value = "Image export cancelled. No files written."
                        return None
                    suffix = suffix.strip()
                    if '/' in suffix or '\\' in suffix:
                        raise ValueError("The image suffix cannot contain path separators.")
                else:
                    suffix = "_1"
                if suffix:
                    requested_suffix = suffix
                    counter = 1
                    while conflicts(suffix):
                        suffix = f"{requested_suffix}_{counter}" if HAS_GUI else f"_{counter + 1}"
                        counter += 1
                    if suffix != requested_suffix:
                        console_log(f"  Image suffix already in use; using {suffix!r} for the whole set.")
                console_log(f"  Image export suffix for the whole set: {suffix!r}")

            # 2. Update Status via Widget (Safe for Jupyter)
            if self.sync.status_widget:
                self.sync.status_widget.value = f"EXPORT START: 0/{total} processed..."
            
            plt.ioff() # Temporary disable interactive display
            console_log(f"\n--- [EXPORT START] Saving High-Quality PNG and TIFF Images for {total} Detectors ---")
            console_log(f"Target Directory: {save_dir_abs}")
            
            failures = []
            for i, d in enumerate(self.sync.dashboards):
                idx = i + 1
                percent = (idx / total) * 100
                msg = f"Processing {d.name}... ({idx}/{total}, {percent:.0f}%)"
                if self.sync.status_widget:
                    self.sync.status_widget.value = msg
                
                console_log(f"  {msg}")
                try:
                    d.export_images(output_dir=target_dir, suffix=suffix)
                except Exception as e:
                    console_log(f"    ! Error exporting {d.name}: {e}")
                    failures.append(f"{d.name}: {e}")
            if failures:
                raise RuntimeError("Image export failed for " + "; ".join(failures))
            
            # 3. Final Summary
            if self.sync.status_widget:
                self.sync.status_widget.value = f"EXPORT COMPLETE: {total} detectors saved."
            plt.ion()

            # Safe Tkinter MessageBox
            if HAS_GUI:
                root_msg = get_tk_root()
                if root_msg:
                    root_msg.attributes("-topmost", True)
                safe_messagebox_showinfo("Export Complete", f"Successfully exported all maps (PNG & TIFF) to:\n{save_dir_abs}", parent=root_msg)
            
            if self.sync.status_widget:
                self.sync.status_widget.value = f"✓ EXPORT COMPLETE: All {total} maps & histograms saved to {save_dir_abs}"
            print(f"\n=======================================================\n[SUCCESS] All {total} detector maps & histograms saved to:\n  {save_dir_abs}\n=======================================================\n", flush=True)
            console_log(f"--- [EXPORT COMPLETE] All {total} detectors saved to {save_dir_abs} ---\n")
            return True
        except Exception as e:
            console_log(f"[ERROR] Exception in save_all_images: {e}")
            if self.sync.status_widget:
                self.sync.status_widget.value = f"IMAGE EXPORT FAILED: {e}"
            import traceback
            traceback.print_exc(file=sys.stderr)
            try:
                sys.__stderr__.write(traceback.format_exc() + "\n")
                sys.__stderr__.flush()
            except:
                pass
            return False
        finally:
            plt.ion()

    def save_pymca_stack_call(self, event=None, normalize=None):
        """Choose raw or normalized ROI-summed XANES, then export the PCA/CA stack."""
        console_log("\n[BUTTON CLICK] 'Save XANES Spectra for PCA/CA' clicked!")
        try:
            if normalize is None:
                if HAS_GUI and tk is not None and messagebox is not None:
                    root = get_tk_root()
                    if root is not None:
                        root.attributes("-topmost", True)
                    normalize = messagebox.askyesnocancel(
                        "PCA/CA Export Data",
                        "Choose the data to export:\n\nYes: I0-normalized XANES (I / I0)\n"
                        "No: Raw XANES (I, without I0 division)\nCancel: Do not export\n\n"
                        "This does not change the dashboard's normalization.",
                        parent=root, default='yes',
                    )
                    if normalize is None:
                        if self.sync.status_widget:
                            self.sync.status_widget.value = "PCA/CA export cancelled. No file saved."
                        return
                else:
                    choice = widgets.Dropdown(
                        description="Data:", options=[("I0-normalized (I / I0)", True), ("Raw (I)", False)],
                        value=True, layout=widgets.Layout(width="350px"),
                    )
                    save_button = widgets.Button(description="Save PCA/CA", button_style="success")
                    cancel_button = widgets.Button(description="Cancel")
                    save_button.on_click(lambda button: self.save_pymca_stack_call(normalize=choice.value))

                    def cancel_export(button):
                        self.pca_export_panel.children = ()
                        if self.sync.status_widget:
                            self.sync.status_widget.value = "PCA/CA export cancelled. No file saved."

                    cancel_button.on_click(cancel_export)
                    self.pca_export_panel.children = (widgets.VBox([
                        widgets.HTML("<b>PCA/CA export</b><br>Choose raw or I0-normalized XANES. Dashboard normalization is unchanged."),
                        choice, widgets.HBox([save_button, cancel_button]),
                    ], layout=widgets.Layout(border="1px solid #ccc", padding="10px")),)
                    if self.sync.status_widget:
                        self.sync.status_widget.value = "Choose the PCA/CA export data below."
                    return

            from save_pymca_stack_h5 import save_pymca_stack_h5
            # Use current state
            roi_ch = self.ctx.get('channel_roi', (0, 255))
            roi_map = self.sync.current_roi
            
            ipfy = getattr(self.sync, 'ipfy_mode', False)
            console_log(f"  [EXPORT] Launching ROI-summed PyMca Stack Export (3D)... (IPFY Mode: {ipfy})")
            console_log(f"  -> Active Channel ROI: {roi_ch}")
            
            # Note: save_pymca_stack_h5 will handle the file dialog
            self.ctx['path_pack']['ipfy_mode'] = ipfy
            self.ctx['path_pack']['use_sdd_calib'] = getattr(self.sync, 'use_sdd_calib', False)
            self.ctx['path_pack']['energy_roi'] = getattr(self.sync, 'energy_roi', None) if self.ctx['path_pack']['use_sdd_calib'] else None
            self.ctx['path_pack']['sdd_calib_data'] = getattr(self.sync, 'sdd_calib_data', {})
            self.ctx['path_pack']['auto_element_roi_info'] = getattr(self.sync, 'auto_element_roi_info', None) or self.ctx.get('path_pack', {}).get('auto_element_roi_info', None)
            console_log("  Calling save_pymca_stack_h5...")
            save_path = save_pymca_stack_h5(self.ctx['path_pack'], channel_roi=roi_ch, map_roi=roi_map, normalize=normalize)
            console_log(f"  save_pymca_stack_h5 returned: {save_path}")
            
            # Automatically update the Jupyter global namespace
            if save_path:
                self.pca_export_panel.children = ()
                if self.sync.status_widget:
                    self.sync.status_widget.value = f"PCA/CA {'normalized' if normalize else 'raw'} stack saved: {os.path.abspath(save_path)}"
                try:
                    from IPython import get_ipython
                    ip = get_ipython()
                    if ip:
                        ip.user_ns['saved_pymca_stack'] = save_path
                        console_log(f"  [AUTO] Variable 'saved_pymca_stack' updated in notebook.")
                except Exception as e:
                    console_log(f"  [WARNING] Failed to update Jupyter namespace: {e}")
            elif self.sync.status_widget:
                self.sync.status_widget.value = "PCA/CA export did not save a file. Check the console/notebook output for details."
            console_log("  Save PyMca stack call complete!")
        except Exception as e:
            console_log(f"[ERROR] Exception in save_pymca_stack_call: {e}")
            if self.sync.status_widget:
                self.sync.status_widget.value = f"PCA/CA export failed: {e}"
            import traceback
            traceback.print_exc(file=sys.stderr)
            try:
                sys.__stderr__.write(traceback.format_exc() + "\n")
                sys.__stderr__.flush()
            except:
                pass

    def save_pymca_4d_stack_call(self, event):
        """Callback for saving full 4D PyMca stack."""
        console_log("\n[BUTTON CLICK] 'Save XRF Spectra for Elemental Analysis using PyMca' clicked!")
        try:
            from save_pymca_4d_stack_h5 import save_pymca_4d_stack_h5
            # Use current state
            roi_ch = self.ctx.get('channel_roi', (0, 255))
            
            ipfy = getattr(self.sync, 'ipfy_mode', False)
            console_log(f"  [EXPORT] Launching Full 4D PyMca Stack Export (4D Cube)... (IPFY Mode: {ipfy})")
            console_log(f"  -> Active Channel ROI (for 3D preview): {roi_ch}")
            
            # Note: save_pymca_4d_stack_h5 will handle the file dialog
            self.ctx['path_pack']['ipfy_mode'] = ipfy
            self.ctx['path_pack']['use_sdd_calib'] = getattr(self.sync, 'use_sdd_calib', False)
            self.ctx['path_pack']['energy_roi'] = getattr(self.sync, 'energy_roi', (1470.0, 1500.0))
            self.ctx['path_pack']['sdd_calib_data'] = getattr(self.sync, 'sdd_calib_data', {})
            self.ctx['path_pack']['auto_element_roi_info'] = getattr(self.sync, 'auto_element_roi_info', None) or self.ctx.get('path_pack', {}).get('auto_element_roi_info', None)
            console_log("  Calling save_pymca_4d_stack_h5...")
            save_path = save_pymca_4d_stack_h5(self.ctx['path_pack'], normalize=True, channel_roi=roi_ch)
            console_log(f"  save_pymca_4d_stack_h5 returned: {save_path}")
            
            # Automatically update the Jupyter global namespace
            if save_path:
                try:
                    from IPython import get_ipython
                    ip = get_ipython()
                    if ip:
                        ip.user_ns['saved_pymca_4d_stack'] = save_path
                        ip.user_ns['saved_pymca_stack'] = save_path # Often used interchangeably for the next step
                        console_log(f"  [AUTO] Variables 'saved_pymca_4d_stack' and 'saved_pymca_stack' updated in notebook.")
                except Exception as e:
                    console_log(f"  [WARNING] Failed to update Jupyter namespace: {e}")
            console_log("  Save PyMca 4D stack call complete!")
        except Exception as e:
            console_log(f"[ERROR] Exception in save_pymca_4d_stack_call: {e}")
            import traceback
            traceback.print_exc(file=sys.stderr)
            try:
                sys.__stderr__.write(traceback.format_exc() + "\n")
                sys.__stderr__.flush()
            except:
                pass

    def plot(self):
        has_mcc_data = (self.ctx['mcc_channels'] and len(self.ctx['mcc_channels']) > 0)
        is_single_energy = (len(self.sync.all_energies) <= 1)
        
        # Determine Grid Layout
        if is_single_energy:
            # Only 1 row: Raw Map(s) if multiple, or just 1 map?
            # Actually, the SummaryDashboard plots spectra. If single energy, spectra are points.
            # User says "we do not need to show the xanes spectra plotting".
            # So we only show maps? But this IS the summary dashboard.
            # If we don't show spectra, this whole figure might be empty or just show 1 point.
            # Let's hide the axes if single energy.
            rows, cols = 1, 1
            # But the SummaryDashboard is designed to show 2x2.
            # Let's just make the axes invisible or return early if single energy?
            # Actually, the user likely wants the WHOLE summary dashboard to be hidden if single energy,
            # but usually they want to see the MAPS. The maps are in DashboardRow.
            # So if single energy, we hide the spectra in SummaryDashboard.
            rows, cols = 1, 1 
        else:
            rows, cols = 2, 2
        fig_id = f"dash_summary_{id(self.sync)}"
        if is_single_energy:
            # We want the UI buttons for a single map/image without XANES plots or XANES-only controls.
            rows, cols = 1, 1
            self.fig, self.ax = plt.subplots(rows, cols, figsize=(8.9, 1.8), squeeze=False, num=fig_id)
            self.ax[0, 0].axis('off')
            btn_y = 0.14
            btn_h = 0.34
            chk_y = 0.60
            chk_h = 0.24
        else:
            is_ext_i0 = (self.ctx.get('ext_i0_values') is not None and "Internal" not in self.ctx.get('i0_source', ''))
            self.fig, self.ax = plt.subplots(rows, cols, figsize=(7.476, 11.256), squeeze=False, num=fig_id, clear=True)
            btn_y = 0.015
            btn_h = 0.04
            chk_y = 0.06
            chk_h = 0.03
            
            ax_raw_sdd = self.ax[0, 0]
            ax_raw_mcc = self.ax[0, 1]
            ax_norm_sdd = self.ax[1, 0]
            ax_norm_mcc = self.ax[1, 1]
            
            fmt = 'o-' if self.ctx.get('show_markers', True) else '-'
            ext_fmt = 'b.-' if self.ctx.get('show_markers', True) else 'b-'
            
            const_offset_dashboard = self.ctx.get('i0_const_offset', 0.0)
            const_op = self.ctx.get('i0_const_op', 'Add')
            if const_offset_dashboard != 0.0:
                if const_op == "Multiply":
                    console_log(f"  [I0 CONFIGURATION] Summary Dashboard loaded with Au Mesh I0 constant multiplication: *{const_offset_dashboard:.4g}")
                elif const_op == "Divide":
                    console_log(f"  [I0 CONFIGURATION] Summary Dashboard loaded with Au Mesh I0 constant division: /{const_offset_dashboard:.4g}")
                else:
                    console_log(f"  [I0 CONFIGURATION] Summary Dashboard loaded with Au Mesh I0 constant offset: {const_offset_dashboard:+.4g}")
            
            # 1. Plot Raw Fluorescence (Top)
            for det in self.ctx['detector_names']:
                label = get_sdd_label(det, self.ctx)
                l, = ax_raw_sdd.plot(self.ctx['calibrated_energies'], self.ctx['summary_data'][det], fmt, label=f"Raw {label}", alpha=0.7)
                self.det_lines_raw[det] = l
            self.avg_line_raw, = ax_raw_sdd.plot(self.ctx['calibrated_energies'], self.ctx['avg_dependence'], 'k-', lw=2, label='All Average')
            self.selected_avg_line_raw, = ax_raw_sdd.plot(self.ctx['calibrated_energies'], self.ctx['avg_dependence'], 'r--', lw=2, label='Selected Average')
            s_name = (self.sync.user_metadata.get('Name') if self.sync.user_metadata else None) or self.ctx.get('sample_name') or self.ctx.get('scan_name')
            title_raw_sdd = format_norm_title("Raw Fluorescence Spectra", s_name)
            ax_raw_sdd.set_title(title_raw_sdd, fontsize=8.5, pad=5)
            self._spectrum_legend(ax_raw_sdd)
            ax_raw_sdd.set_xlabel("Energy (eV)"); ax_raw_sdd.set_ylabel("Raw Counts")

            # 2. Plot Raw MCC
            self.ax_raw_ext = None
            const_offset = self.ctx.get('i0_const_offset', 0.0)
            
            # If external I0 is used, plot on a secondary right-hand Y-axis (twinx) so differences in scale
            # (e.g. 0-10 vs 6000-11000) don't squash internal I0 & TEY to flat lines at zero
            if is_ext_i0:
                self.ax_raw_ext = ax_raw_mcc.twinx()
                if const_offset != 0.0:
                    if const_op == "Multiply":
                        ext_lbl = f"Raw External I0 (*{const_offset:.4g})"
                    elif const_op == "Divide":
                        ext_lbl = f"Raw External I0 (/{const_offset:.4g})"
                    else:
                        ext_lbl = f"Raw External I0 ({const_offset:+.4g})"
                else:
                    ext_lbl = "Raw External I0"
                l_ext, = self.ax_raw_ext.plot(self.ctx['calibrated_energies'], self.ctx['ext_i0_values'], ext_fmt, lw=1.5, label=ext_lbl)
                self.ext_i0_line_raw = l_ext
                self.ax_raw_ext.set_ylabel("Raw External I0 (Counts)", color='b', fontsize=8.5)
                self.ax_raw_ext.tick_params(axis='y', labelcolor='b', labelsize=8)
                
            # If internal I0 has a constant offset or smoothing, plot original unmodified mcc1 for comparison
            if self.ctx.get('mcc_data', {}).get('mcc1_original') is not None:
                orig_mcc1 = self.ctx['mcc_data']['mcc1_original']
                if not np.allclose(orig_mcc1, self.ctx['mcc_data']['mcc1']):
                    ax_raw_mcc.plot(self.ctx['calibrated_energies'], orig_mcc1, color='gray', alpha=0.5, linestyle=':', label='Original Au Mesh I0 (mcc1)')

            for ch in (self.ctx.get('mcc_channels') or []):
                key = f'mcc{ch}'
                data = self.ctx.get('mcc_data', {}).get(key, [])
                if len(data) > 0 and not np.all(np.array(data) == 0):
                    m_fmt = 's-' if self.ctx.get('show_markers', True) else '-'
                    base_label = MCC_NAMES.get(ch, f'mcc{ch}')
                    if is_ext_i0 and ch == 1:
                        lbl = "Raw Scan Au Mesh (mcc1)"
                    elif ch == 1 and "Internal" in self.ctx.get('i0_source', ''):
                        if const_offset != 0.0:
                            if const_op == "Multiply":
                                lbl = f"Raw Au Mesh I0 * {const_offset:.4g} (mcc1)"
                            elif const_op == "Divide":
                                lbl = f"Raw Au Mesh I0 / {const_offset:.4g} (mcc1)"
                            else:
                                lbl = f"Raw Au Mesh I0 {const_offset:+.4g} (mcc1)"
                        else:
                            lbl = "Raw Au Mesh I0 (mcc1)"
                    elif ch == 2:
                        lbl = "Raw Photodiode (mcc2)"
                    elif ch == 4:
                        lbl = "Raw TEY of Sample (mcc4)"
                    else:
                        lbl = f"Raw {base_label}"
                    l, = ax_raw_mcc.plot(self.ctx['calibrated_energies'], data, m_fmt, label=lbl)
                    self.mcc_lines_raw[ch] = l

            title_raw_mcc = format_norm_title("Raw Scalar Spectra", s_name)
            ax_raw_mcc.set_title(title_raw_mcc, fontsize=8.5, pad=5)
            ax_raw_mcc.set_xlabel("Energy (eV)")
            if is_ext_i0:
                ax_raw_mcc.set_ylabel("Counts/Intensity")
                ax_raw_mcc.relim()
                ax_raw_mcc.autoscale_view(scalex=False, scaley=True)
                self._spectrum_legend(ax_raw_mcc, self.ax_raw_ext)
            else:
                ax_raw_mcc.set_ylabel("Counts/Intensity")
                self._spectrum_legend(ax_raw_mcc)

            # 3. Plot Normalized Fluorescence
            if self.ctx.get('ext_i0_values') is not None:
                i0_init = self.ctx['ext_i0_values']
            else:
                i0_init = np.array(self.ctx['mcc_data'].get('mcc1', np.ones(len(self.ctx['calibrated_energies']))))
            
            i0_init = np.abs(np.asarray(i0_init, dtype=float))
            i0_init = np.where(np.isfinite(i0_init) & (i0_init > 0), i0_init, np.nan)
            
            norm_avg_init = []
            for det in self.ctx['detector_names']:
                label = get_sdd_label(det, self.ctx)
                norm_data = self.ctx['summary_data'][det] / i0_init
                l, = ax_norm_sdd.plot(self.ctx['calibrated_energies'], norm_data, fmt, label=f"Normalized {label}", alpha=0.7)
                self.det_lines_norm[det] = l
                norm_avg_init.append(norm_data)
            if norm_avg_init:
                avg_norm_init_plot = _present_mean(np.asarray(norm_avg_init), axis=0)
            else:
                avg_norm_init_plot = np.zeros(len(self.ctx['calibrated_energies']))
                
            self.avg_line_norm, = ax_norm_sdd.plot(self.ctx['calibrated_energies'], avg_norm_init_plot, 'k-', lw=2, label='All Average')
            self.selected_avg_line_norm, = ax_norm_sdd.plot(self.ctx['calibrated_energies'], avg_norm_init_plot, 'r--', lw=2, label='Selected Average')
            i0_src = self.ctx.get('i0_source', 'mcc1')
            if self.sync.i0_calib_enabled and "Internal" not in i0_src and "Energy Shift:" not in i0_src:
                i0_src += f" (Energy Shift: {self.sync.i0_energy_shift:+.2f} eV)"
            
            roi_str = f"{self.sync.energy_roi[0]:.1f}-{self.sync.energy_roi[1]:.1f} eV" if self.sync.use_sdd_calib else f"Ch{self.sync.channel_roi[0]}-{self.sync.channel_roi[1]}"
            title_norm_sdd = format_norm_title("Normalized Fluorescence\nSpectra", s_name, roi_str)
            ax_norm_sdd.set_title(title_norm_sdd, fontsize=8.5, pad=5)
            self._spectrum_legend(ax_norm_sdd)
            ax_norm_sdd.set_xlabel("Energy (eV)"); ax_norm_sdd.set_ylabel("Normalized Intensity")

            # 4. Plot Normalized MCC
            self.ax_norm_ext = None
            if is_ext_i0:
                self.ax_norm_ext = ax_norm_mcc.twinx()
                l_ext_norm, = self.ax_norm_ext.plot(self.ctx['calibrated_energies'], np.where(np.isfinite(i0_init), 1.0, np.nan), ext_fmt, lw=1.5, label="Normalized External I0 (=1.0)")
                self.ext_i0_line_norm = l_ext_norm
                self.ax_norm_ext.set_ylabel("Normalized External I0", color='b', fontsize=8.5)
                self.ax_norm_ext.tick_params(axis='y', labelcolor='b', labelsize=8)
                self.ax_norm_ext.set_ylim(0.0, 1.2)

            for ch in (self.ctx.get('mcc_channels') or []):
                key = f'mcc{ch}'
                data = self.ctx.get('mcc_data', {}).get(key, [])
                if len(data) > 0 and not np.all(np.array(data) == 0):
                    data = np.array(data)
                    i0_safe = i0_init
                    norm_mcc = data / i0_safe
                    m_fmt = 's-' if self.ctx.get('show_markers', True) else '-'
                    base_label = MCC_NAMES.get(ch, f'mcc{ch}')
                    if is_ext_i0 and ch == 1:
                        lbl = "Normalized Scan Mesh (mcc1) / External I0"
                    elif ch == 1 and "Internal" in self.ctx.get('i0_source', ''):
                        lbl = "Normalized Au Mesh I0 = 1.0 (mcc1)"
                    elif ch == 2:
                        if is_ext_i0:
                            lbl = "Normalized Photodiode (mcc2) / External I0"
                        elif "Internal" in self.ctx.get('i0_source', ''):
                            lbl = "Normalized Photodiode (mcc2) / Au Mesh I0 (mcc1)"
                        else:
                            lbl = "Normalized Photodiode (mcc2)"
                    elif ch == 4:
                        if is_ext_i0:
                            lbl = "Normalized TEY of Sample (mcc4) / External I0"
                        elif "Internal" in self.ctx.get('i0_source', ''):
                            lbl = "Normalized TEY of Sample (mcc4) / Au Mesh I0 (mcc1)"
                        else:
                            lbl = "Normalized TEY of Sample (mcc4)"
                    else:
                        lbl = f"Normalized {base_label}"
                    l, = ax_norm_mcc.plot(self.ctx['calibrated_energies'], norm_mcc, m_fmt, label=lbl)
                    self.mcc_lines_norm[ch] = l
            title_norm_mcc = format_norm_title("Normalized Scalar Spectra", s_name)
            ax_norm_mcc.set_title(title_norm_mcc, fontsize=8.5, pad=5)
            ax_norm_mcc.set_xlabel("Energy (eV)")
            if is_ext_i0:
                ax_norm_mcc.set_ylabel("Normalized Intensity")
                ax_norm_mcc.relim()
                ax_norm_mcc.autoscale_view(scalex=False, scaley=True)
                self._spectrum_legend(ax_norm_mcc, self.ax_norm_ext)
            else:
                ax_norm_mcc.set_ylabel("Normalized Intensity")
                self._spectrum_legend(ax_norm_mcc)
            
            # Enable interactive hover tooltips for all XANES summary spectrum lines
            all_xanes_lines = []
            for d, l in self.det_lines_raw.items():
                if l is not None: all_xanes_lines.append(l)
            if getattr(self, 'avg_line_raw', None) is not None: all_xanes_lines.append(self.avg_line_raw)
            if getattr(self, 'selected_avg_line_raw', None) is not None: all_xanes_lines.append(self.selected_avg_line_raw)

            for m, l in self.mcc_lines_raw.items():
                if l is not None: all_xanes_lines.append(l)
            if getattr(self, 'ext_i0_line_raw', None) is not None:
                all_xanes_lines.append(self.ext_i0_line_raw)

            for d, l in self.det_lines_norm.items():
                if l is not None: all_xanes_lines.append(l)
            if getattr(self, 'avg_line_norm', None) is not None: all_xanes_lines.append(self.avg_line_norm)
            if getattr(self, 'selected_avg_line_norm', None) is not None: all_xanes_lines.append(self.selected_avg_line_norm)

            for m, l in self.mcc_lines_norm.items():
                if l is not None: all_xanes_lines.append(l)
            if getattr(self, 'ext_i0_line_norm', None) is not None:
                all_xanes_lines.append(self.ext_i0_line_norm)

            if all_xanes_lines:
                try:
                    self.cursor_xanes = mplcursors.cursor(all_xanes_lines, hover=True)
                    self.cursor_xanes.connect("add", _mark_hover_annotation)
                    @self.cursor_xanes.connect("add")
                    def _on_xanes_hover(sel):
                        lbl = sel.artist.get_label()
                        x_val = sel.target[0]
                        y_val = sel.target[1]
                        sel.annotation.set_text(f"{lbl}\nEnergy: {x_val:.2f} eV\nIntensity: {y_val:.4g}")
                        sel.annotation.get_bbox_patch().set(fc="white", alpha=0.92, edgecolor='navy', boxstyle="round,pad=0.4")
                        sel.annotation.set_color('black')
                        sel.annotation.set_zorder(1000)
                except Exception as _e_cur:
                    print(f"  [Warning] Unable to attach hover cursor to XANES spectra: {_e_cur}")
        
        if not is_single_energy:
            self.fig.tight_layout(rect=(0, 0.15, 1, 0.96), pad=1.2, h_pad=2.5, w_pad=3)
            self._reserve_legend_space()

        # Bottom row buttons - Adjusted positions to avoid overlapping x-axis labels
        ax_chk = self.fig.add_axes([0.02, chk_y, 0.35, chk_h])
        self.chk_meta = CheckButtons(ax_chk, ["Add Sample Specific Information\nto File Header"], [self.sync.full_metadata])
        for text in self.chk_meta.labels:
            text.set_fontsize(7)
        def toggle_meta(label):
            self.sync.full_metadata = not self.sync.full_metadata
            if self.sync.full_metadata:
                self.edit_metadata_call()
        self.chk_meta.on_clicked(toggle_meta)

        ax_edit_meta = self.fig.add_axes([0.38, chk_y, 0.10, chk_h])
        self.btn_edit_meta = Button(ax_edit_meta, 'Edit Metadata', color='lightgreen', hovercolor='palegreen')
        self.btn_edit_meta.on_clicked(self.edit_metadata_call); self.btn_edit_meta.label.set_fontsize(7)

        available_dets = list(self.ctx['detector_names'])
        if getattr(self.sync, 'selected_detectors', None) is None:
            self.sync.selected_detectors = list(available_dets)

        def figure_button(rect, label, callback):
            if self.ctx.get('notebook', False):
                return None
            button = Button(self.fig.add_axes(rect), label, color='yellow', hovercolor='khaki')
            button.on_clicked(callback)
            button.label.set_fontsize(7)
            return button

        if is_single_energy:
            self.chk_sdd = None
            self.btn_save_xanes = None
            self.btn_save_pm3d = None

            self.btn_save_xrd = figure_button(
                [0.02, btn_y, 0.11, btn_h], 'Save XRD\nSpectra', self.save_consolidated_xrd_spectrum)

            label_toggle = "Switch to\nPolygon" if self.sync.mode == 'rect' else "Switch to\nRectangle"
            self.btn_toggle = figure_button(
                [0.15, btn_y, 0.13, btn_h], label_toggle, self.toggle_selection_mode)

            label_theme = "Switch to\nGray" if self.sync.use_color else "Switch to\nColor"
            self.btn_theme = figure_button(
                [0.30, btn_y, 0.11, btn_h], label_theme, self.toggle_theme)

            self.btn_save_imgs = figure_button(
                [0.43, btn_y, 0.11, btn_h], 'Save All\nImages', self.request_image_export)

            self.btn_save_pm4d = figure_button(
                [0.56, btn_y, 0.30, btn_h], 'Save XRF Spectra for Elemental\nAnalysis using PyMca', self.save_pymca_4d_stack_call)
        else:
            # SDD Detector Selector for Averaging
            init_states = [(d in self.sync.selected_detectors) for d in available_dets]
            
            sdd_check_height = max(chk_h, 0.16 * (len(available_dets) + 1) / self.fig.get_figheight())
            ax_chk_sdd = self.fig.add_axes([0.50, chk_y, 0.45, sdd_check_height])
            self.chk_sdd = CheckButtons(ax_chk_sdd, [f"Average {d}" for d in available_dets], init_states)
            for text in self.chk_sdd.labels:
                text.set_fontsize(7)
                
            def on_sdd_check_toggle(label):
                status_tuple = self.chk_sdd.get_status()
                active_dets = [available_dets[i] for i, status in enumerate(status_tuple) if status]
                self.sync.broadcast_selected_detectors(active_dets)

            self.chk_sdd.on_clicked(on_sdd_check_toggle)

            self.btn_save_xanes = figure_button(
                [0.02, btn_y, 0.06, btn_h], 'Save XANES\nSpectra', self.save_summary_csv)

            self.btn_save_xrd = figure_button(
                [0.10, btn_y, 0.07, btn_h], 'Save XRD\nSpectra', self.save_consolidated_xrd_spectrum)
            
            label_toggle = "Switch to\nPolygon" if self.sync.mode == 'rect' else "Switch to\nRectangle"
            self.btn_toggle = figure_button(
                [0.18, btn_y, 0.09, btn_h], label_toggle, self.toggle_selection_mode)

            label_theme = "Switch to\nGray" if self.sync.use_color else "Switch to\nColor"
            self.btn_theme = figure_button(
                [0.28, btn_y, 0.08, btn_h], label_theme, self.toggle_theme)

            self.btn_save_imgs = figure_button(
                [0.37, btn_y, 0.08, btn_h], 'Save All\nImages', self.request_image_export)

            self.btn_save_pm3d = figure_button(
                [0.46, btn_y, 0.14, btn_h], 'Save XANES\nSpectra for PCA/CA', self.save_pymca_stack_call)

            self.btn_save_pm4d = figure_button(
                [0.61, btn_y, 0.24, btn_h], 'Save XRF Spectra for Elemental\nAnalysis using PyMca', self.save_pymca_4d_stack_call)
        
        # top row elements removed as energy selector is now a decoupled widget
        
        # Enable double-click to copy to clipboard
        self.fig.canvas.mpl_connect('button_press_event', _on_dashboard_click)
        try:
            self.fig.canvas.draw_idle()
        except Exception:
            pass

def read_csv_with_comments(filepath):
    """Read delimited data and comment column metadata, including UTF-8 BOM exports."""
    import re
    import pandas as pd
    
    comment_lines = []
    first_data_line = None
    delimiter = ','
    
    with open(filepath, 'r', encoding='utf-8-sig') as f:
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

def display_i0_preview_figure(fig):
    """Renders and displays an I0 preview figure inline in Jupyter notebooks or CLI."""
    try:
        from IPython.display import display, Image
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        display(Image(data=buf.getvalue()))
    except Exception as e:
        try:
            plt.show()
        except Exception:
            pass
    finally:
        try:
            plt.close(fig)
        except Exception:
            pass

def render_i0_preview(x_sorted, y_sorted, y_proc, label_name="Au Mesh I0 (mcc1)", mod_desc_list=None, od_vals=None, od_comp="", shift=0.0):
    """Constructs and displays a matplotlib preview figure comparing raw I0 to processed I0."""
    try:
        if mod_desc_list is None:
            mod_desc_list = []
        top_desc = ", ".join(mod_desc_list) if mod_desc_list else "Raw"
        top_label = f"Modified ({top_desc})" if mod_desc_list else f"Raw {label_name}"

        if od_vals is not None and len(od_vals) == len(x_sorted):
            fig = plt.figure(figsize=(5.6, 3.6))
            gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1], hspace=0.18)
            ax_top = fig.add_subplot(gs[0, 0])
            ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)

            # Top subplot: Raw vs Modified I0
            ax_top.plot(x_sorted, y_sorted, color='gray', linestyle='--', alpha=0.6, label=f'Raw {label_name}')
            x_plot = x_sorted + shift if shift != 0.0 else x_sorted
            ax_top.plot(x_plot, y_proc, 'b.-', label=top_label, linewidth=1.5)
            ax_top.set_ylabel(label_name, fontsize=8.5)
            title_text = f"I0 Preview: {label_name}"
            if mod_desc_list:
                title_text += f" [{top_desc}]"
            ax_top.set_title(title_text, fontsize=9.5, fontweight='bold')
            ax_top.legend(loc='best', fontsize=7.5)
            ax_top.grid(True, linestyle='--', alpha=0.6)
            plt.setp(ax_top.get_xticklabels(), visible=False)

            # Bottom subplot: Optical Density curve
            ax_bot.plot(x_sorted, od_vals, color='#2ca02c', linewidth=1.8, label=f"OD ({od_comp})")
            ax_bot.set_xlabel("Energy (eV)", fontsize=8.5)
            ax_bot.set_ylabel("Optical Density", fontsize=8.5)
            ax_bot.legend(loc='best', fontsize=7.5)
            ax_bot.grid(True, linestyle='--', alpha=0.6)
        else:
            fig, ax = plt.subplots(figsize=(5.6, 2.7))
            ax.plot(x_sorted, y_sorted, color='gray', linestyle='--', alpha=0.6, label=f'Raw {label_name}')
            x_plot = x_sorted + shift if shift != 0.0 else x_sorted
            ax.plot(x_plot, y_proc, 'b.-', label=top_label, linewidth=1.5)
            ax.set_xlabel("Energy (eV)", fontsize=9)
            ax.set_ylabel(label_name, fontsize=9)
            title_text = f"I0 Preview: {label_name}"
            if mod_desc_list:
                title_text += f" [{top_desc}]"
            ax.set_title(title_text, fontsize=10, fontweight='bold')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.6)

        display_i0_preview_figure(fig)
    except Exception as e_prev:
        console_log(f"  ! Preview plot rendering error: {e_prev}")

def compute_modified_i0(x_sorted, y_sorted, do_smooth, smooth_window, do_const, const_op, const_val, do_shift, shift_val, do_od, od_comp, od_dens, od_thick, od_autoscale):
    """Computes processed I0 curve, optical density values, and description list based on active settings."""
    y_proc = np.array(y_sorted.copy(), dtype=float)
    mod_desc = []
    extra_str = ""
    od_vals = None

    # 1. Smoothing
    if do_smooth:
        w = int(smooth_window)
        if w % 2 == 0: w += 1
        if w < 3: w = 3
        if len(y_proc) >= w:
            try:
                y_proc = savgol_filter(y_proc, window_length=w, polyorder=2)
                mod_desc.append(f"Smoothed w={w}")
                extra_str += f" (Smoothed w={w})"
            except Exception as e_sm:
                console_log(f"    ! Smoothing calculation error: {e_sm}")
        else:
            console_log(f"    ! Data length ({len(y_proc)}) smaller than window ({w}); smoothing skipped.")

    # 2. Constant Modification
    if do_const and const_val != 0.0:
        if const_op == "Multiply":
            y_proc = y_proc * const_val
            mod_desc.append(f"Scale *{const_val:.4g}")
            extra_str += f" (* Constant: {const_val:.4g})"
        elif const_op == "Divide":
            if const_val != 0:
                y_proc = y_proc / const_val
                mod_desc.append(f"Scale /{const_val:.4g}")
                extra_str += f" (/ Constant: {const_val:.4g})"
            else:
                console_log("    ! Constant division by zero avoided.")
        else: # Add
            y_proc = y_proc + const_val
            mod_desc.append(f"Offset {const_val:+.4g}")
            extra_str += f" (+ Constant: {const_val:+.4g})"

    # 3. Energy Calibration Shift (external I0 only)
    if do_shift and shift_val != 0.0:
        mod_desc.append(f"Shift {shift_val:+.2f} eV")
        extra_str += f" (Shift {shift_val:+.2f} eV)"

    # 4. Optical Density (sf.py Henke DB)
    if do_od and HAS_SF:
        try:
            od_raw = sf(od_comp, x_sorted, result_type='od', density=od_dens, thickness=od_thick)
            if od_raw is not None:
                od_vals = np.array(od_raw, dtype=float)
                od_safe = np.maximum(od_vals, 1e-12)
                y_od_div = y_proc / od_safe
                if od_autoscale:
                    mean_orig = np.nanmean(y_proc)
                    mean_div = np.nanmean(y_od_div)
                    if mean_div != 0 and not np.isnan(mean_div):
                        y_od_div = y_od_div * (mean_orig / mean_div)
                y_proc = y_od_div
                mod_desc.append(f"OD-Div ({od_comp})")
                extra_str += f" (Divided by OD: {od_comp} density={od_dens} g/cm^3 thickness={od_thick} um{' auto-scaled' if od_autoscale else ''})"
            else:
                console_log(f"    ! OD calculation returned None for '{od_comp}'.")
        except Exception as e_od:
            console_log(f"    ! OD calculation error: {e_od}")

    return y_proc, od_vals, mod_desc, extra_str

def _i0_preview_widget(x_sorted, y_sorted, label_name, allow_energy_shift, on_finish,
                       curves=None, include_settings=False):
    """Preview and apply headless I0 processing without blocking Jupyter callbacks."""
    x_sorted = np.asarray(x_sorted, dtype=float)
    y_sorted = np.asarray(y_sorted, dtype=float)
    if curves is None:
        curves = [(label_name, x_sorted, y_sorted)]
    else:
        curves = [(name, np.asarray(x, dtype=float), np.asarray(y, dtype=float))
                  for name, x, y in curves]
    curve_selector = widgets.Dropdown(
        options=[(name, index) for index, (name, _, _) in enumerate(curves)],
        description="Scan:", layout=widgets.Layout(width="900px")
    )
    smooth = widgets.Checkbox(value=False, description="Smooth", indent=False)
    window = widgets.IntText(value=11, description="# of Points:", continuous_update=False)
    constant = widgets.Checkbox(value=False, description="Constant", indent=False)
    operation = widgets.Dropdown(
        options=["Add", "Multiply", "Divide"], value="Add", description="Operation:",
    )
    constant_value = widgets.FloatText(value=0.0, description="Value:", continuous_update=False)
    shift_enabled = widgets.Checkbox(value=False, description="Energy shift", indent=False)
    shift_value = widgets.FloatText(value=0.0, description="Shift (eV):", continuous_update=False)
    od_enabled = widgets.Checkbox(value=False, description="Divide by OD", indent=False)
    od_compound = widgets.Text(value="BN", description="Compound:", continuous_update=False)
    od_density = widgets.FloatText(
        value=2.1, description="Density (g/cm³):", continuous_update=False,
    )
    od_thickness = widgets.FloatText(
        value=0.1, description="Thickness (µm):", continuous_update=False,
    )
    od_autoscale = widgets.Checkbox(value=True, description="Auto-scale OD", indent=False)
    image = widgets.Image(
        format="png", layout=widgets.Layout(width="560px", height="auto", max_width="100%"),
    )
    status = widgets.HTML()
    apply_button = widgets.Button(description="Apply", button_style="success")
    cancel_button = widgets.Button(description="Cancel", button_style="")
    state = {"result": None}

    def update_preview(change=None):
        state["result"] = None
        apply_button.disabled = True
        try:
            if smooth.value and (window.value < 3 or window.value % 2 == 0):
                raise ValueError("Smoothing point count must be odd and at least 3.")
            if constant.value and operation.value in ("Multiply", "Divide") and constant_value.value == 0:
                raise ValueError("The multiplication or division constant must be nonzero.")
            if constant.value and not np.isfinite(constant_value.value):
                raise ValueError("The constant must be finite.")
            if allow_energy_shift and shift_enabled.value and not np.isfinite(shift_value.value):
                raise ValueError("The energy shift must be finite.")
            if od_enabled.value and not HAS_SF:
                raise ValueError("Optical density calculation is unavailable.")
            settings = dict(
                do_smooth=smooth.value, smooth_window=window.value,
                do_const=constant.value, const_op=operation.value, const_val=constant_value.value,
                do_shift=allow_energy_shift and shift_enabled.value, shift_val=shift_value.value,
                do_od=od_enabled.value, od_comp=od_compound.value, od_dens=od_density.value,
                od_thick=od_thickness.value, od_autoscale=od_autoscale.value,
            )
            calculated = []
            for name, x, y in curves:
                if len(x) != len(y) or len(x) == 0:
                    raise ValueError(f"{name}: I0 energy and intensity arrays must have matching, nonzero lengths.")
                if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                    raise ValueError(f"{name}: I0 energies and intensities must be finite.")
                if smooth.value and window.value > len(y):
                    raise ValueError(f"{name}: smoothing point count cannot exceed {len(y)} points.")
                processed = compute_modified_i0(x, y, **settings)
                if smooth.value and not any(desc.startswith("Smoothed w=") for desc in processed[2]):
                    raise ValueError(f"{name}: smoothing calculation failed.")
                if od_enabled.value and processed[1] is None:
                    raise ValueError(f"{name}: optical density calculation failed; check the compound and parameters.")
                if not np.all(np.isfinite(processed[0])):
                    raise ValueError(f"{name}: the modified I0 contains non-finite values.")
                calculated.append(processed)
            _, current_x, current_y = curves[curve_selector.value]
            y_proc, od_vals, descriptions, extra = calculated[curve_selector.value]
            shifted = allow_energy_shift and shift_enabled.value and shift_value.value != 0.0
            fig = Figure(figsize=(7, 5.5 if od_vals is not None else 4))
            FigureCanvasAgg(fig)
            if od_vals is not None:
                ax, od_ax = fig.subplots(2, 1, sharex=True, height_ratios=(1.6, 1))
                od_ax.plot(current_x, od_vals, color="#2ca02c", label=f"OD ({od_compound.value})")
                od_ax.set_ylabel("Optical Density")
                od_ax.set_xlabel("Energy (eV)")
                od_ax.grid(True, linestyle="--", alpha=0.4)
                od_ax.legend()
            else:
                ax = fig.subplots()
                ax.set_xlabel("Energy (eV)")
            ax.plot(current_x, current_y, color="gray", linestyle="--", label="Original I0")
            if descriptions:
                ax.plot(current_x + (shift_value.value if shifted else 0.0), y_proc,
                        color="blue", label="Modified I0")
            ax.set_ylabel("Counts")
            ax.set_title("I0 preview" + (": " + ", ".join(descriptions) if descriptions else ""))
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            for preview_ax in fig.axes:
                preview_ax.tick_params(colors="black", labelsize=11, width=1.5)
                preview_ax.xaxis.label.set_color("black")
                preview_ax.yaxis.label.set_color("black")
                preview_ax.xaxis.label.set_fontsize(12)
                preview_ax.yaxis.label.set_fontsize(12)
                for spine in preview_ax.spines.values():
                    spine.set_color("black")
                    spine.set_linewidth(1.8)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=200)
            image.value = buf.getvalue()
            state["result"] = (
                y_proc, extra, constant_value.value if constant.value else 0.0,
                operation.value if constant.value else "Add", shifted,
                shift_value.value if shifted else 0.0
            )
            if include_settings:
                state["result"] += (settings,)
            status.value = ("Preview updated. Apply to use the modified I0; Cancel uses the original."
                            if descriptions else "No modifications selected. Apply or Cancel uses the original I0.")
            apply_button.disabled = False
        except (ValueError, TypeError, ArithmeticError) as error:
            status.value = f"<b style='color:red;'>{escape(str(error))}</b>"

    def finish(result):
        apply_button.disabled = True
        cancel_button.disabled = True
        on_finish(result)

    apply_button.on_click(lambda button: finish(state["result"]) if state["result"] is not None else None)
    def cancel(button):
        y = curves[curve_selector.value][2]
        result = (y.copy(), "", 0.0, "Add", False, 0.0)
        finish(result + (None,) if include_settings else result)

    cancel_button.on_click(cancel)
    controls = [smooth, window, constant, operation, constant_value, od_enabled,
                od_compound, od_density, od_thickness, od_autoscale]
    if allow_energy_shift:
        controls.extend([shift_enabled, shift_value])
    for control in controls:
        control.layout = widgets.Layout(
            width="125px" if isinstance(control, widgets.Checkbox) else "70px",
            margin="0", flex="0 0 auto",
        )
    if len(curves) > 1:
        controls.append(curve_selector)
    for control in controls:
        control.observe(update_preview, names="value")
    rows = [
        widgets.HTML(f"<b>I0 preview: {escape(label_name)}</b>"),
    ]
    if len(curves) > 1:
        rows.append(curve_selector)
    control_rows = [[smooth, window], [constant, operation, constant_value]]
    if allow_energy_shift:
        control_rows.append([shift_enabled, shift_value])
    control_rows.append([od_enabled, od_compound, od_density, od_thickness, od_autoscale])

    def labeled_control(control):
        if isinstance(control, widgets.Checkbox):
            return control
        label_width = 84 if control in (window, operation, shift_value, od_compound) else 110
        label = widgets.Label(
            control.description,
            layout=widgets.Layout(
                width=f"{label_width}px", margin="0", flex="0 0 auto",
                display="flex", justify_content="flex-start",
            ),
        )
        control.tooltip = control.description
        control.description = ""
        return widgets.HBox(
            [label, control],
            layout=widgets.Layout(
                width=f"calc({label_width}px + {control.layout.width} + 4px)",
                flex="0 0 auto", align_items="center", grid_gap="4px",
            ),
        )

    rows.extend(
        widgets.HBox(
            [labeled_control(control) for control in row],
            layout=widgets.Layout(flex_flow="row nowrap", align_items="center", grid_gap="4px"),
        )
        for row in control_rows
    )
    rows.extend([
        image, status, widgets.HBox([apply_button, cancel_button])
    ])
    update_preview()
    return widgets.VBox(rows)


def configure_and_preview_i0_headless(x_sorted, y_sorted, label_name="Au Mesh I0 (mcc1)", allow_energy_shift=False):
    """
    Headless interactive configuration and inline preview for I0 (Internal or External).
    Menu-driven loop: each adjustment (smoothing, constant, OD, shift) immediately
    renders an inline preview plot, allowing the user to inspect results and change
    parameters before accepting.
    """
    x_sorted = np.asarray(x_sorted, dtype=float)
    y_sorted = np.asarray(y_sorted, dtype=float)

    initial_action = None
    while True:
        try:
            print(f"\n--- Configure {label_name} ---")
            print(f"Configure {label_name} (Smoothing, Constant, OD{', Shift' if allow_energy_shift else ''})?")
            print(f"  Options: [y] Yes/configure | [N] No (use raw) | [p] Preview raw | [s] Smoothing")
            mod_ans = input("Choice [y/N/p/s, default: N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            mod_ans = 'n'

        if mod_ans in ('p', 'preview'):
            console_log(f"\n--- [I0 PREVIEW] Raw {label_name} ---")
            render_i0_preview(x_sorted, y_sorted, y_sorted, label_name=label_name, mod_desc_list=[])
            continue
        elif mod_ans in ('s', 'smooth', 'smoothing'):
            initial_action = 's'
            break
        elif mod_ans in ('c', 'const', 'constant'):
            initial_action = 'c'
            break
        elif mod_ans in ('d', 'od'):
            initial_action = 'd'
            break
        elif mod_ans in ('y', 'yes'):
            break
        else:
            # Default to no modifications
            return y_sorted.copy(), "", 0.0, 'Add', False, 0.0

    do_smooth = False
    smooth_window = 11
    do_const = False
    const_op = 'Add'
    const_val = 0.0
    do_shift = False
    shift_val = 0.0
    do_od = False
    od_comp = "BN"
    od_dens = 2.1
    od_thick = 0.1
    od_autoscale = True

    pending_cmd = initial_action

    while True:
        y_proc, od_vals, mod_desc, extra_str = compute_modified_i0(
            x_sorted, y_sorted,
            do_smooth, smooth_window,
            do_const, const_op, const_val,
            do_shift, shift_val,
            do_od, od_comp, od_dens, od_thick, od_autoscale
        )

        if pending_cmd is not None:
            cmd = pending_cmd
            pending_cmd = None
        else:
            sm_status = f"ON (w={smooth_window})" if do_smooth else "OFF"
            cn_status = f"ON ({const_op} {const_val:.4g})" if (do_const and const_val != 0.0) else "OFF"
            od_status = f"ON ({od_comp})" if do_od else "OFF"
            sh_status = f"ON ({shift_val:+.2f} eV)" if (do_shift and shift_val != 0.0) else "OFF"
            shift_opt = " | [e] Shift" if allow_energy_shift else ""
            shift_stat = f" | Shift: {sh_status}" if allow_energy_shift else ""

            print(f"\n--- Current {label_name} Settings ---")
            print(f"  Smoothing: {sm_status} | Constant: {cn_status} | OD: {od_status}{shift_stat}")
            print(f"  Commands: [s] Smoothing | [c] Constant | [d] Optical Density{shift_opt} | [p] Re-plot | [r] Reset | [Enter/y] Accept | [q] Cancel")

            try:
                cmd = input("Command [s/c/d/p/r/y/q, default: Accept]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                cmd = 'y'

        if cmd in ('', 'y', 'accept', 'ok'):
            if mod_desc:
                print(f"✓ Modified {label_name} accepted: {', '.join(mod_desc)}")
            else:
                print(f"✓ Using raw {label_name} (no modifications applied).")
            return y_proc, extra_str, (const_val if do_const else 0.0), const_op, (do_shift and shift_val != 0.0), shift_val

        elif cmd in ('q', 'cancel', 'quit'):
            print(f"✓ Modifications cancelled; using raw {label_name}.")
            return y_sorted.copy(), "", 0.0, 'Add', False, 0.0

        elif cmd in ('r', 'reset'):
            do_smooth = False
            do_const = False
            const_val = 0.0
            do_shift = False
            shift_val = 0.0
            do_od = False
            print("  ✓ All modifications reset to raw.")
            render_i0_preview(x_sorted, y_sorted, y_sorted, label_name=label_name, mod_desc_list=[])

        elif cmd in ('p', 'preview', 'plot'):
            render_i0_preview(
                x_sorted, y_sorted, y_proc,
                label_name=label_name,
                mod_desc_list=mod_desc,
                od_vals=od_vals,
                od_comp=od_comp,
                shift=shift_val if do_shift else 0.0
            )

        elif cmd in ('s', 'smooth', 'smoothing'):
            cur = f"ON (w={smooth_window})" if do_smooth else "OFF"
            print(f"\n  Configure Smoothing (currently {cur})")
            print("  Options: [y] Turn ON/change | [n] Turn OFF")
            ans = input("  Choice [y/n]: ").strip().lower()
            if ans in ('n', 'no', 'off'):
                do_smooth = False
                print("    ✓ Smoothing turned OFF")
            else:
                do_smooth = True
                print(f"    Window length (odd integer >= 3, default {smooth_window})")
                w_in = input(f"    Window length [{smooth_window}]: ").strip()
                if w_in:
                    try:
                        w = int(w_in)
                        if w % 2 == 0: w += 1
                        if w < 3: w = 3
                        smooth_window = w
                    except ValueError:
                        print("    ! Invalid window integer; keeping default.")
                print(f"    ✓ Smoothing set to window={smooth_window}")

            # Recompute and IMMEDIATELY render preview plot!
            y_proc, od_vals, mod_desc, extra_str = compute_modified_i0(
                x_sorted, y_sorted,
                do_smooth, smooth_window,
                do_const, const_op, const_val,
                do_shift, shift_val,
                do_od, od_comp, od_dens, od_thick, od_autoscale
            )
            console_log(f"\n--- [I0 PREVIEW] Modified {label_name} (Smoothing: {'w=' + str(smooth_window) if do_smooth else 'OFF'}) ---")
            render_i0_preview(
                x_sorted, y_sorted, y_proc,
                label_name=label_name,
                mod_desc_list=mod_desc,
                od_vals=od_vals,
                od_comp=od_comp,
                shift=shift_val if do_shift else 0.0
            )

        elif cmd in ('c', 'const', 'constant'):
            cur = f"{const_op} {const_val:.4g}" if (do_const and const_val != 0.0) else "OFF"
            print(f"\n  Modify by Constant (currently {cur})")
            print("  Options: [y] Turn ON/change | [n] Turn OFF")
            ans = input("  Choice [y/n]: ").strip().lower()
            if ans in ('n', 'no', 'off'):
                do_const = False
                const_val = 0.0
                print("    ✓ Constant modification turned OFF")
            else:
                print(f"    Operation: '+' (Add), '*' (Multiply), or '/' (Divide) [default '{const_op}']")
                op_in = input("    Operation [+, *, /]: ").strip()
                if op_in in ('+', '*', '/'):
                    const_op = "Multiply" if op_in == '*' else ("Divide" if op_in == '/' else "Add")
                val_in = input("    Constant value (e.g. 100, 1.25): ").strip()
                if val_in:
                    try:
                        const_val = float(val_in)
                        do_const = True
                        print(f"    ✓ Constant set: {const_op} {const_val:.4g}")
                    except ValueError:
                        print("    ! Invalid float value.")

            # Recompute and IMMEDIATELY render preview plot!
            y_proc, od_vals, mod_desc, extra_str = compute_modified_i0(
                x_sorted, y_sorted,
                do_smooth, smooth_window,
                do_const, const_op, const_val,
                do_shift, shift_val,
                do_od, od_comp, od_dens, od_thick, od_autoscale
            )
            console_log(f"\n--- [I0 PREVIEW] Modified {label_name} (Constant: {const_op + ' ' + str(const_val) if do_const else 'OFF'}) ---")
            render_i0_preview(
                x_sorted, y_sorted, y_proc,
                label_name=label_name,
                mod_desc_list=mod_desc,
                od_vals=od_vals,
                od_comp=od_comp,
                shift=shift_val if do_shift else 0.0
            )

        elif cmd in ('d', 'od', 'density'):
            if not HAS_SF:
                print("  ! sf.py module or Henke database not found; Optical Density unavailable.")
            else:
                cur = f"{od_comp}" if do_od else "OFF"
                print(f"\n  Divide by Optical Density (currently {cur})")
                print("  Options: [y] Turn ON/change | [n] Turn OFF")
                ans = input("  Choice [y/n]: ").strip().lower()
                if ans in ('n', 'no', 'off'):
                    do_od = False
                    print("    ✓ OD division turned OFF")
                else:
                    do_od = True
                    comp_in = input(f"    Compound formula [{od_comp}]: ").strip()
                    if comp_in: od_comp = comp_in
                    d_in = input(f"    Density (g/cm3) [{od_dens}]: ").strip()
                    if d_in:
                        try: od_dens = float(d_in)
                        except: pass
                    t_in = input(f"    Thickness (microns) [{od_thick}]: ").strip()
                    if t_in:
                        try: od_thick = float(t_in)
                        except: pass
                    sc_in = input(f"    Auto-scale magnitude to original I0? [Y/n]: ").strip().lower()
                    od_autoscale = (sc_in != 'n')
                    print(f"    ✓ OD division configured for {od_comp}")

            # Recompute and IMMEDIATELY render preview plot!
            y_proc, od_vals, mod_desc, extra_str = compute_modified_i0(
                x_sorted, y_sorted,
                do_smooth, smooth_window,
                do_const, const_op, const_val,
                do_shift, shift_val,
                do_od, od_comp, od_dens, od_thick, od_autoscale
            )
            console_log(f"\n--- [I0 PREVIEW] Modified {label_name} (OD: {od_comp if do_od else 'OFF'}) ---")
            render_i0_preview(
                x_sorted, y_sorted, y_proc,
                label_name=label_name,
                mod_desc_list=mod_desc,
                od_vals=od_vals,
                od_comp=od_comp,
                shift=shift_val if do_shift else 0.0
            )

        elif cmd in ('e', 'shift') and allow_energy_shift:
            cur = f"{shift_val:+.2f} eV" if (do_shift and shift_val != 0.0) else "OFF"
            print(f"\n  Apply Energy Shift (currently {cur})")
            print("  Options: [y] Turn ON/change | [n] Turn OFF")
            ans = input("  Choice [y/n]: ").strip().lower()
            if ans in ('n', 'no', 'off'):
                do_shift = False
                shift_val = 0.0
                print("    ✓ Energy shift turned OFF")
            else:
                s_in = input("    Energy shift in eV (e.g. +0.5, -1.2) [0.0]: ").strip()
                if s_in:
                    try:
                        shift_val = float(s_in)
                        do_shift = (shift_val != 0.0)
                        print(f"    ✓ Energy shift set to {shift_val:+.2f} eV")
                    except ValueError:
                        print("    ! Invalid float value.")

            # Recompute and IMMEDIATELY render preview plot!
            y_proc, od_vals, mod_desc, extra_str = compute_modified_i0(
                x_sorted, y_sorted,
                do_smooth, smooth_window,
                do_const, const_op, const_val,
                do_shift, shift_val,
                do_od, od_comp, od_dens, od_thick, od_autoscale
            )
            console_log(f"\n--- [I0 PREVIEW] Modified {label_name} (Shift: {shift_val:+.2f} eV) ---")
            render_i0_preview(
                x_sorted, y_sorted, y_proc,
                label_name=label_name,
                mod_desc_list=mod_desc,
                od_vals=od_vals,
                od_comp=od_comp,
                shift=shift_val if do_shift else 0.0
            )
        else:
            print("  ! Unknown command. Use [s] Smoothing, [c] Constant, [d] OD, [p] Plot, [r] Reset, [Enter] Accept, [q] Cancel.")

# --- Main Entry Point ---

def _i0_source_widget(start_dir, on_select, on_cancel, *, external_only=False):
    from analyze_sgm_bsky_data import browse_beamline_data

    source = widgets.RadioButtons(
        options=[("Internal Au Mesh I0 (mcc1)", "internal"), ("External I0 file", "external")],
        description="Source:",
    )
    details = widgets.VBox()
    status = widgets.HTML()
    proceed = widgets.Button(description="Preview I0", button_style="success")
    cancel = widgets.Button(description="Cancel plotting")
    energy = widgets.Dropdown(description="Energy:")
    intensity = widgets.Dropdown(description="Intensity:")
    selection = None

    def show_error(error):
        status.value = f"<b style='color:red;'>{escape(str(error))}</b>"

    def load_file(path):
        nonlocal selection
        selection = None
        details.children = (browser,)
        proceed.disabled = True
        status.value = ""
        try:
            frame = read_csv_with_comments(path)
            frame.columns = frame.columns.str.strip()
            if len(frame.columns) < 2 or not frame.columns.is_unique:
                raise ValueError("The I0 file needs separate, uniquely named energy and intensity columns.")
            energy.options = intensity.options = list(frame.columns)
            energy.value = next((col for col in frame if 'energy' in col.lower()), frame.columns[0])
            candidates = [col for col in frame if col != energy.value]
            intensity.value = next((col for col in candidates if any(
                name in col.lower() for name in ('i0', 'intensity', 'norm', 'tey')
            )), candidates[0])
            selection = path, frame
            details.children = (browser, widgets.HTML(f"Selected: {escape(os.path.basename(path))}"),
                                widgets.HBox([energy, intensity]))
            proceed.disabled = False
        except (OSError, ValueError, TypeError) as error:
            show_error(error)

    browser = browse_beamline_data(
        start_dir=start_dir, on_load=load_file, file_filter=('.csv', '.txt'),
        title="Select external I0", auto_display=False,
    )

    def update_source(change):
        nonlocal selection
        selection = None
        status.value = ""
        internal = source.value == "internal"
        details.children = () if internal else (browser,)
        proceed.disabled = not internal

    def preview(button):
        status.value = ""
        result = None
        if source.value == "external":
            if selection is None:
                show_error("Select an external I0 file first.")
                return
            path, frame = selection
            e_col, i_col = energy.value, intensity.value
            if e_col == i_col:
                show_error("Choose different energy and intensity columns.")
                return
            x = pd.to_numeric(frame[e_col], errors='coerce').to_numpy()
            y = pd.to_numeric(frame[i_col], errors='coerce').to_numpy()
            valid = np.isfinite(x) & np.isfinite(y)
            order = np.argsort(x[valid])
            if not len(order):
                show_error("No valid energy and intensity pairs found.")
                return
            result = (path, frame, e_col, i_col, x[valid][order], y[valid][order])
        proceed.disabled = cancel.disabled = True
        on_select(result)

    source.observe(update_source, names="value")
    proceed.on_click(preview)
    cancel.on_click(lambda button: on_cancel())
    if external_only:
        source.value = "external"
        return widgets.VBox([details, status, widgets.HBox([proceed, cancel])])
    return widgets.VBox([widgets.HTML("<b>I0 normalization source</b>"), source, details,
                         status, widgets.HBox([proceed, cancel])])


def _plot_sgm_bsky_data(path_pack, representative_energy=None, channel_roi=(0, 256), xrf_roi=None, auto_element_roi: bool = False, element=None, n_sigma: float = 2.0, roll_shift=0, as_scatter_plot: bool = False, map_roi=None, contrast=None, show_markers: bool = True, output_csv: bool = False, energy_shift=0.0, mcc_channels=None, mcc_to_map=None, x_trim=0.0, y_trim=0.0, save_images: bool = False, fixed_roi: bool = False, use_color: bool = True, use_full_metadata: bool = False, histogram_scope: str = 'full', *, notebook=False):
    """
    Beautiful Stack Dashboard (Refactored for Fresh Starts).
    """
    # REFINED RESET: Close only existing dashboard figures to prevent ghosting 
    # without destroying unrelated user plots.
    for i in plt.get_fignums():
        label = plt.figure(i).get_label()
        if any(prefix in label for prefix in ['dash_', 'align_fig_', 'merger_fig_']):
            plt.close(i)

    global _GLOBAL_SUMMARY_DASH, _GLOBAL_SYNC_OBJ
    _GLOBAL_SUMMARY_DASH = None; _GLOBAL_SYNC_OBJ = None

    try:
        if not path_pack: return
        
        # Disable auto-display temporarily to allow wrapping plots in VBox
        plt.ioff()
        
        # 1. Path Setup
        save_dir = path_pack.get('save_dir')
        if not save_dir or save_dir == 'N/A':
            h5_path = path_pack.get('h5_file_path') or path_pack.get('h5_dir')
            if h5_path:
                abs_h5 = os.path.abspath(h5_path)
                raw_dir = os.path.dirname(abs_h5) if os.path.isfile(abs_h5) or not os.path.isdir(abs_h5) else abs_h5
                from analyze_sgm_bsky_data import resolve_preprocessed_save_dir
                save_dir = resolve_preprocessed_save_dir(raw_dir)
            else:
                save_dir = os.getcwd()
        scan_name = path_pack.get('scan_name', 'sdd_stack')
        sample_name = path_pack.get('sample_name')
        if (not sample_name or sample_name == 'N/A') and not path_pack.get('legacy_format'):
            h5_ref = path_pack.get('h5_file_path') or path_pack.get('h5_dir')
            sample_name = resolve_sample_name(h5_ref, scan_name=scan_name)
        if (not sample_name or sample_name == 'N/A') and not path_pack.get('legacy_format'):
            sample_name = extract_sample_name(scan_name) or scan_name
        
        # Override alignment params if present in path_pack (e.g. from interactive_roll_align)
        if roll_shift == 0 and 'roll_shift' in path_pack:
            roll_shift = path_pack['roll_shift']
        if x_trim == 0.0 and 'x_trim' in path_pack:
            x_trim = path_pack['x_trim']
        if y_trim == 0.0 and 'y_trim' in path_pack:
            y_trim = path_pack['y_trim']
        
        # 2. Data Preparation
        all_energies = np.array(sorted(path_pack['energies']))
        if representative_energy is None:
            if len(all_energies) > 0:
                representative_energy = all_energies[len(all_energies) // 2]
                print(f"  [Auto Select] Defaulting to middle energy: {representative_energy:.2f} eV")
            else:
                representative_energy = 0.0
                print("  [Warning] No energies found in path_pack.")

        x_coords_raw, y_coords_raw = path_pack.get('x', np.array([])), path_pack.get('y', np.array([]))
        detector_names = sorted(path_pack['sdd_files'].keys())
        calibrated_energies = all_energies + energy_shift
        
        # 2.5 Ensure coordinate lengths match; individual files may be shorter.
        actual_num_s = min(x_coords_raw.size, y_coords_raw.size)
        if x_coords_raw.size != y_coords_raw.size:
            print(f"  [Warning] Coordinate arrays have different lengths "
                  f"({x_coords_raw.size} X, {y_coords_raw.size} Y); using {actual_num_s} coordinate pairs.")

        x_coords = x_coords_raw[:actual_num_s]
        y_coords = y_coords_raw[:actual_num_s]
        
        if x_coords.size > 0 and y_coords.size > 0:
            eb_x1, eb_x2 = np.min(x_coords) + x_trim, np.max(x_coords) - x_trim
            eb_y1, eb_y2 = np.min(y_coords) + y_trim, np.max(y_coords) - y_trim
        else:
            eb_x1, eb_x2, eb_y1, eb_y2 = 0.0, 1.0, 0.0, 1.0

        if map_roi is None:
            map_roi = [eb_x1, eb_x2, eb_y1, eb_y2]
        
        # Ensure map_roi is within bounds and properly formatted [x1, x2, y1, y2]
        map_roi = [max(min(map_roi[0], map_roi[1]), eb_x1), min(max(map_roi[0], map_roi[1]), eb_x2),
                   max(min(map_roi[2], map_roi[3]), eb_y1), min(max(map_roi[2], map_roi[3]), eb_y2)]

        # --- Automatic Element Region of Interest (ROI) Detection & Peak Fitting ---
        detected_element = element
        detected_edge = None
        if auto_element_roi or (element is not None):
            fit_res = elem_roi_utils.auto_detect_and_fit_stack_roi(
                path_pack,
                representative_energy=representative_energy,
                map_roi=map_roi,
                element_override=element,
                n_sigma=n_sigma,
                verbose=True
            )
            if fit_res and 'xrf_roi' in fit_res:
                xrf_roi = fit_res['xrf_roi']
                detected_element = fit_res['element']
                detected_edge = fit_res['edge']
                path_pack['auto_element_roi_info'] = fit_res
        elif element is None and len(all_energies) > 1 and not path_pack.get('legacy_format'):
            # Detect element for UI label if filename contains it
            detected_element, detected_edge = elem_roi_utils.infer_scan_element_and_edge(path_pack)

        # Resolve xrf_roi (energy in eV) vs channel_roi (detector channels)
        calib_data_tmp = sdd_calib.load_calibration()
        if xrf_roi is not None:
            xrf_roi = (float(min(xrf_roi)), float(max(xrf_roi)))
            if calib_data_tmp and detector_names:
                first_det = detector_names[0]
                ch1, ch2 = sdd_calib.get_calibrated_bounds(xrf_roi[0], xrf_roi[1], first_det, calib_data_tmp)
                channel_roi = (ch1, ch2)
            print(f"  [ROI Init] Specified xrf_roi: {xrf_roi[0]:.1f}-{xrf_roi[1]:.1f} eV (derived channel_roi: {channel_roi})")
        else:
            print(f"  [ROI Init] Specified channel_roi: {channel_roi}")

        print(f"--- SDD Stack Dashboard: {scan_name} ---")
        if sample_name and sample_name != scan_name:
            print(f"  Sample:   {sample_name}")
        print(f"  [Metadata] Full Headers: {'Enabled' if use_full_metadata else 'Disabled'}")
        print(f"  Location: {save_dir}")
        if path_pack.get('h5_dir') and save_dir != path_pack.get('h5_dir'):
            print(f"  [Output Redirection] Raw read from: {path_pack['h5_dir']}")
            print(f"  [Output Redirection] Results save to: {save_dir}")
        print(f"  [Alignment] Roll Shift: {roll_shift} | Trim: X={x_trim:.3f} mm, Y={y_trim:.3f} mm")
        
        # Load and display SDD calibration metadata
        calib_data = sdd_calib.load_calibration()
        if calib_data and "_metadata" in calib_data:
            meta = calib_data["_metadata"]
            scan_used = meta.get("scan_used", "Unknown / Not recorded")
            edges_used = meta.get("edges_used", "Unknown / Not recorded")
            last_updated = meta.get("last_updated", "Unknown")
            print(f"  [SDD Calibration] Calibrated using scan: {scan_used}")
            print(f"  [SDD Calibration] Edges used: {edges_used}")
            print(f"  [SDD Calibration] Last updated: {last_updated}")
        else:
            print("  [SDD Calibration] No calibration metadata found.")

        # Auto-detect MCC channels if not passed explicitly
        if mcc_channels is None and path_pack.get('mcc_files'):
            if mcc_to_map is not None:
                # Synchronize spectral channels with mapped channels requested by user
                mcc_channels = list(mcc_to_map)
                # Keep channel 1 (Au Mesh) available for I0 normalization and spectra if present
                if 1 not in mcc_channels and path_pack.get('mcc_files'):
                    mcc_channels = [1] + mcc_channels
            else:
                mcc_channels = [1, 4]

        if mcc_to_map is None:
            if not detector_names and mcc_channels:
                mcc_to_map = list(mcc_channels)
            elif mcc_channels:
                mcc_to_map = [ch for ch in [1, 4] if ch in mcc_channels]
            else:
                mcc_to_map = []

        summary_data = {det: [] for det in detector_names}
        avg_maps = {det: None for det in detector_names}
        avg_map_counts = {}
        stack_maps = {det: np.full((len(all_energies), x_coords.size), np.nan, dtype=np.float32) for det in detector_names}

        # mcc_channels are for the spectrum; mcc_to_map are for spatial images
        all_mccs = sorted(list(set((mcc_channels or []) + (mcc_to_map or []) + ([1] if path_pack.get('mcc_files') else []))))
        mcc_maps = {f'mcc{ch}': np.full((len(all_energies), x_coords.size), np.nan, dtype=np.float32) for ch in all_mccs}
        mcc_data = {f'mcc{ch}': [] for ch in all_mccs}
        
        # We also need average maps for MCCs that are mapped
        for ch in (mcc_to_map or []):
            avg_maps[f'mcc{ch}'] = None

        print(f"  Mapping detectors: {detector_names} | MCC channels to map: {mcc_to_map} | Spectral MCC: {mcc_channels}")
        print("  Pass 1: Pre-loading energy dependence...")
        for e_idx, energy in enumerate(all_energies):
            for det_name in detector_names:
                p = path_pack['sdd_files'][det_name].get(energy)
                if not p or not sdd_source_exists(p):
                    print(f"  [Warning] Missing {det_name} data at {energy} eV.")
                    summary_data[det_name].append(np.nan); continue
                try:
                    s2d = read_sdd_source(p)[:x_coords.size]
                    num_s = len(s2d)
                    if roll_shift != 0: s2d = np.roll(s2d, shift=roll_shift, axis=0)
                    if xrf_roi is not None and calib_data:
                        ch1_d, ch2_d = sdd_calib.get_calibrated_bounds(xrf_roi[0], xrf_roi[1], det_name, calib_data)
                        ch_slice_d = slice(ch1_d, ch2_d)
                    else:
                        ch_slice_d = slice(channel_roi[0], channel_roi[1] + 1)
                    inten = np.sum(s2d[:, ch_slice_d], axis=1)
                    if num_s != x_coords.size:
                        print(f"  [Warning] {det_name} at {energy} eV has {num_s} of {x_coords.size} scan points; "
                              "available rows are mapped in file order and missing positions are unverified.")
                    m = get_dynamic_mask(x_coords[:num_s], y_coords[:num_s], x_trim, y_trim, roi=map_roi)
                    summary_data[det_name].append(np.sum(s2d[m, ch_slice_d]) if np.any(m) else np.nan)
                    stack_maps[det_name][e_idx, :num_s] = inten
                except Exception as e:
                    print(f"  [Error] Failed to load {det_name} at {energy} eV: {e}")
                    summary_data[det_name].append(np.nan)
            
            if all_mccs:
                mf = path_pack['mcc_files'].get(energy)
                current_mcc_vals = {ch: np.nan for ch in all_mccs}
                if mf and os.path.exists(mf):
                    try:
                        # Robustly read CSV/TSV without skipping the header if it contains column names
                        df = pd.read_csv(mf) if mf.endswith('.csv') else pd.read_table(mf)
                        
                        # Clean column names (handle headers starting with # and remove whitespace)
                        df.columns = [str(c).replace('#', '').strip() for c in df.columns]
                        
                        num_pts = min(len(df), x_coords.size, y_coords.size)
                        if len(df) != x_coords.size:
                            print(f"  [Warning] MCC at {energy} eV has {len(df)} of {x_coords.size} scan points; "
                                  "available rows are mapped in file order and missing positions are unverified.")
                        m_mcc = get_dynamic_mask(x_coords[:num_pts], y_coords[:num_pts], x_trim, y_trim, roi=map_roi)
                        
                        for ch in all_mccs:
                            # Try multiple variants for MCC column names (case-insensitive & fuzzy)
                            col = None
                            ch_str = str(ch).lower()
                            for c in df.columns:
                                c_lower = c.lower()
                                if c_lower in [f'ch{ch_str}', f'mcc{ch_str}', f'ch_{ch_str}', f'mcc_{ch_str}', ch_str]:
                                    col = c
                                    break
                                if ch == 1 and c_lower in ['i0', 'aumesh', 'i0_aumesh', 'au_mesh', 'mesh', 'scaler1_ch1']:
                                    col = c
                                    break
                                if ch == 2 and c_lower in ['photodiode', 'diode', 'pd', 'scaler1_ch2']:
                                    col = c
                                    break
                                if ch == 3 and c_lower in ['aux', 'auxiliary', 'scaler1_ch3']:
                                    col = c
                                    break
                                if ch == 4 and c_lower in ['tey', 'sample', 'tey_sample', 'scaler1_ch4']:
                                    col = c
                                    break
                            
                            if col is not None:
                                col_data = df[col].values
                                pts = min(len(col_data), x_coords.size)
                                mcc_maps[f'mcc{ch}'][e_idx, :pts] = col_data[:pts]
                                
                                selected = np.asarray(col_data[:num_pts][m_mcc], dtype=float)
                                if np.any(np.isfinite(selected)):
                                    current_mcc_vals[ch] = float(_present_mean(selected, axis=0))
                            else:
                                print(f"  [Warning] MCC channel {ch} not found in {mf}. Available: {list(df.columns)}")
                    except Exception as e:
                        print(f"  [Error] Failed to load MCC file {mf}: {e}")
                else:
                    print(f"  [Warning] Missing MCC data at {energy} eV.")
                
                # Commit values once per energy step to prevent double-appends or mismatches
                for ch in all_mccs:
                    mcc_data[f'mcc{ch}'].append(current_mcc_vals[ch])

        for name in avg_maps:
            maps = mcc_maps[name] if name.startswith('mcc') else stack_maps[name]
            avg_maps[name], avg_map_counts[name] = _present_sum_and_count(maps, axis=0)

        has_valid_summary = False
        if detector_names:
            for det in detector_names:
                vals = summary_data[det]
                if len(vals) > 0 and not np.all(np.isnan(vals)):
                    has_valid_summary = True
                    break

        if has_valid_summary:
            avg_dependence = _present_mean(np.asarray([summary_data[det] for det in detector_names]), axis=0)
        else:
            avg_dependence = np.zeros(len(all_energies))

        # ---- EXTERNAL I0 PROMPT ----
        root_i0 = None
        external_selection = None
        if notebook:
            external_selection = yield None
            use_internal = external_selection is None
        elif not HAS_GUI:
            try:
                print("\n--- I0 Normalization Selection ---")
                print("Use INTERNAL Au Mesh I0 (mcc1) for I0 normalization?")
                print("  Options: [Y] Internal Au Mesh I0 (mcc1) | [n] External I0 CSV")
                ans = input("Choice [Y/n, default: Y]: ").strip().lower()
                use_internal = not (ans == 'n' or ans == 'no')
            except (EOFError, KeyboardInterrupt):
                use_internal = True
        else:
            root_i0 = get_tk_root()
            if root_i0:
                root_i0.withdraw()
            use_internal = safe_messagebox_askyesno("I0 Selection", "Use INTERNAL Au Mesh I0 (mcc1) for I0 normalization?\n\n(Select 'No' to load an EXTERNAL I0 CSV)")
        
        use_ext = not use_internal
        
        ext_i0_values = None
        context_ext_i0_df = None
        context_ext_i0_cols = None
        context_ext_i0_raw_xy = None
        i0_source = "Internal: Au Mesh I0 (mcc1)" if (mcc_channels and 1 in mcc_channels) else "None (Raw Only)"
        
        if use_ext:
            ext_path = external_selection[0] if external_selection is not None else None
            if external_selection is None:
                func_i0 = getattr(filedialog, 'askopenfilename', 'askopenfilename') if filedialog else 'askopenfilename'
                ext_path = safe_filedialog_call(
                    func_i0,
                    title="Select External I0 CSV",
                    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
                )
            if ext_path:
                try:
                    if external_selection is not None:
                        _, ext_df, e_col, i_col, x_sorted, y_sorted = external_selection
                        selected_e_col, selected_i_col = e_col, i_col
                        label = f"{os.path.basename(ext_path)} [{i_col}]"
                        y_sorted, extra_str, const_offset_val, const_op, cal_en, cal_val = yield (x_sorted, y_sorted, label, True)
                    else:
                        ext_df = read_csv_with_comments(ext_path)
                        ext_df.columns = [c.strip() for c in ext_df.columns]
                        e_col = next((c for c in ext_df.columns if 'energy' in c.lower()), ext_df.columns[0])
                        i_col = next((c for c in ext_df.columns if any(k in c.lower() for k in ['i0', 'intensity', 'norm', 'tey'])), ext_df.columns[1])

                    if external_selection is None and HAS_GUI and tk is not None:
                        dialog = ExternalI0PreviewDialog(root_i0, ext_df, e_col, i_col)
                        dialog.attributes("-topmost", True)
                        try:
                            dialog.deiconify()
                            dialog.lift()
                            dialog.focus_force()
                            dialog.grab_set()
                        except Exception:
                            pass
                        dialog.mainloop()
                        
                        if dialog.result:
                            selected_e_col, selected_i_col, x_sorted, y_sorted, extra_str, cal_en, cal_val = dialog.result[:7]
                            const_offset_val = dialog.result[7] if len(dialog.result) > 7 else getattr(dialog, 'const_val', 0.0)
                            const_op = dialog.result[8] if len(dialog.result) > 8 else getattr(dialog, 'const_op', 'Add')
                        else:
                            selected_e_col, selected_i_col = None, None
                    elif external_selection is None:
                        # Terminal fallback
                        print(f"\n[External I0 Loaded] Columns: {list(ext_df.columns)}")
                        print(f"  Auto-selected Energy column: '{e_col}'")
                        print(f"  Auto-selected Intensity/I0 column: '{i_col}'")
                        selected_e_col = e_col
                        selected_i_col = i_col
                        # Parse coordinates
                        x_raw = pd.to_numeric(ext_df[selected_e_col], errors='coerce').values
                        y_raw = pd.to_numeric(ext_df[selected_i_col], errors='coerce').values
                        valid_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
                        sort_idx = np.argsort(x_raw[valid_mask])
                        x_sorted = x_raw[valid_mask][sort_idx]
                        y_sorted = y_raw[valid_mask][sort_idx]
                        
                        label = f"{os.path.basename(ext_path)} [{selected_i_col}]"
                        y_proc, extra_str, const_offset_val, const_op, cal_en, cal_val = configure_and_preview_i0_headless(
                            x_sorted, y_sorted, label_name=label, allow_energy_shift=True
                        )
                        y_sorted = y_proc

                    if selected_e_col and selected_i_col:
                        if const_offset_val == 0.0 and extra_str:
                            import re
                            m_const = re.search(r'\(([+*\/])\s*Constant:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)', extra_str)
                            if m_const:
                                try:
                                    op_char = m_const.group(1)
                                    const_offset_val = float(m_const.group(2))
                                    const_op = "Multiply" if op_char == "*" else ("Divide" if op_char == "/" else "Add")
                                except Exception:
                                    pass
                        path_pack['i0_const_offset'] = const_offset_val
                        path_pack['i0_const_op'] = const_op
                        
                        # Store raw sorted data for on-the-fly shift adjustments
                        context_ext_i0_df = ext_df
                        context_ext_i0_cols = (selected_e_col, selected_i_col)
                        context_ext_i0_raw_xy = (x_sorted, y_sorted)

                        # Use np.interp (requires strictly increasing x, which happens after sorting)
                        shift = cal_val if cal_en else 0.0
                        ext_i0_values = np.interp(calibrated_energies, x_sorted + shift, y_sorted)
                        i0_source = f"{os.path.basename(ext_path)} [{selected_i_col}]{extra_str}"
                        # Set initial calibration state from dialog
                        path_pack['i0_calib_enabled'] = cal_en
                        path_pack['i0_energy_shift'] = cal_val

                        if const_offset_val != 0.0:
                            console_log("\n" + "=" * 70)
                            if const_op == "Multiply":
                                console_log(f"  [I0 CONFIGURATION] A constant was multiplied with External I0: *{const_offset_val:.4g}")
                                console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original * ({const_offset_val:.4g})")
                            elif const_op == "Divide":
                                console_log(f"  [I0 CONFIGURATION] External I0 was divided by a constant: /{const_offset_val:.4g}")
                                console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original / ({const_offset_val:.4g})")
                            else:
                                console_log(f"  [I0 CONFIGURATION] A constant was added to External I0: {const_offset_val:+.4g}")
                                console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original + ({const_offset_val:+.4g})")
                            console_log(f"  [I0 CONFIGURATION] Normalization Source: {i0_source}")
                            console_log("=" * 70 + "\n")
                        else:
                            console_log(f"\n  [I0 CONFIGURATION] Normalization Source: {i0_source}\n")
                except Exception as e:
                    if notebook:
                        raise
                    safe_messagebox_showerror("Error", f"Failed to load external I0: {e}")
        elif use_internal and not path_pack.get('legacy_format'):
            try:
                # Extract mcc1 values from mcc_data, mcc_maps, or path_pack['mcc_data']
                mcc1_vals = None
                if 'mcc1' in mcc_data and len(mcc_data['mcc1']) > 0 and np.any(mcc_data['mcc1']):
                    mcc1_vals = np.array(mcc_data['mcc1'])
                elif '1' in mcc_data and len(mcc_data['1']) > 0 and np.any(mcc_data['1']):
                    mcc1_vals = np.array(mcc_data['1'])
                elif 'mcc1' in mcc_maps and mcc_maps['mcc1'] is not None:
                    mcc1_vals = np.nanmean(mcc_maps['mcc1'], axis=1)

                if mcc1_vals is None or len(mcc1_vals) == 0:
                    # Fallback extraction from raw path_pack mcc_data
                    path_mcc = path_pack.get('mcc_data', {})
                    all_e = path_pack.get('energies', [])
                    ch_names = path_pack.get('mcc_channel_names', [])
                    mcc1_idx = 0
                    for idx, name in enumerate(ch_names):
                        if any(k in str(name).lower() for k in ['i0', 'ch1', 'mcc1', 'mesh', '1']):
                            mcc1_idx = idx
                            break
                    
                    extracted = []
                    for e in all_e:
                        tbl = path_mcc.get(e)
                        if tbl is not None and len(tbl) > 0:
                            col = tbl[:, mcc1_idx] if (tbl.ndim > 1 and mcc1_idx < tbl.shape[1]) else tbl.flatten()
                            val = np.nanmean(col)
                            extracted.append(0.0 if np.isnan(val) else val)
                        else:
                            extracted.append(0.0)
                    if len(extracted) > 0:
                        mcc1_vals = np.array(extracted)

                if mcc1_vals is not None and len(mcc1_vals) > 0:
                    # Always show the I0 preview dialog (even for a single energy) when a GUI is available
                    if notebook or not HAS_GUI:
                        min_len = min(len(calibrated_energies), len(mcc1_vals))
                        x_raw = np.array(calibrated_energies[:min_len], dtype=float)
                        y_raw = np.array(mcc1_vals[:min_len], dtype=float)
                        # Ensure strictly increasing energy coordinates for interpolation
                        sort_idx = np.argsort(x_raw)
                        x_sorted = x_raw[sort_idx]
                        y_sorted = y_raw[sort_idx]

                        if notebook:
                            y_proc, extra_str, const_offset_val, const_op, _, _ = yield (x_sorted, y_sorted, "Au Mesh I0 (mcc1)", False)
                        else:
                            y_proc, extra_str, const_offset_val, const_op, _, _ = configure_and_preview_i0_headless(
                                x_sorted, y_sorted, label_name="Au Mesh I0 (mcc1)", allow_energy_shift=False
                            )

                        path_pack['i0_const_offset'] = const_offset_val
                        path_pack['i0_const_op'] = const_op
                        ext_i0_values = np.interp(calibrated_energies, x_sorted, y_proc)
                        i0_source = f"Internal: Au Mesh I0 (mcc1){extra_str}"
                        path_pack['i0_calib_enabled'] = False
                        path_pack['i0_energy_shift'] = 0.0

                        if 'mcc1' in mcc_data and len(mcc_data['mcc1']) > 0:
                            mcc_data['mcc1_original'] = np.array(mcc_data['mcc1']).copy()
                        mcc_data['mcc1'] = ext_i0_values
                        if 'mcc1' in mcc_maps and mcc_maps['mcc1'] is not None:
                            mcc_maps['mcc1_original'] = mcc_maps['mcc1'].copy()
                            if const_offset_val != 0.0:
                                if const_op == "Multiply":
                                    mcc_maps['mcc1'] = (mcc_maps['mcc1'] * const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                elif const_op == "Divide" and const_offset_val != 0.0:
                                    mcc_maps['mcc1'] = (mcc_maps['mcc1'] / const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                else:
                                    mcc_maps['mcc1'] = (mcc_maps['mcc1'] + const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                if 'mcc1' in avg_maps and avg_maps['mcc1'] is not None:
                                    avg_maps['mcc1'], avg_map_counts['mcc1'] = _present_sum_and_count(mcc_maps['mcc1'], axis=0)
                            if 'mcc_maps' not in path_pack or not isinstance(path_pack['mcc_maps'], dict):
                                path_pack['mcc_maps'] = mcc_maps.copy()
                            else:
                                path_pack['mcc_maps']['mcc1'] = mcc_maps['mcc1']
                        if 'mcc_data' not in path_pack or not isinstance(path_pack['mcc_data'], dict):
                            path_pack['mcc_data'] = mcc_data.copy()
                        else:
                            path_pack['mcc_data']['mcc1'] = ext_i0_values
                    else:
                        min_len = min(len(calibrated_energies), len(mcc1_vals))
                        int_df = pd.DataFrame({'Energy': calibrated_energies[:min_len], 'Au Mesh I0 (mcc1)': mcc1_vals[:min_len]})
                        dialog = ExternalI0PreviewDialog(root_i0, int_df, 'Energy', 'Au Mesh I0 (mcc1)')
                        dialog.title("Internal Au Mesh I0 (mcc1) Preview")
                        dialog.attributes("-topmost", True)
                        try:
                            dialog.deiconify()
                            dialog.lift()
                            dialog.focus_force()
                            dialog.grab_set()
                        except Exception:
                            pass
                        dialog.mainloop()
                        
                        if dialog.result:
                            selected_e_col, selected_i_col, x_sorted, y_sorted, extra_str, cal_en, cal_val = dialog.result[:7]
                            const_offset_val = dialog.result[7] if len(dialog.result) > 7 else getattr(dialog, 'const_val', 0.0)
                            const_op = dialog.result[8] if len(dialog.result) > 8 else getattr(dialog, 'const_op', 'Add')
                            if const_offset_val == 0.0 and extra_str:
                                import re
                                m_const = re.search(r'\(([+*\/])\s*Constant:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)', extra_str)
                                if m_const:
                                    try:
                                        op_char = m_const.group(1)
                                        const_offset_val = float(m_const.group(2))
                                        const_op = "Multiply" if op_char == "*" else ("Divide" if op_char == "/" else "Add")
                                    except Exception:
                                        pass
                            path_pack['i0_const_offset'] = const_offset_val
                            path_pack['i0_const_op'] = const_op
                            ext_i0_values = np.interp(calibrated_energies, x_sorted, y_sorted)
                            i0_source = f"Internal: Au Mesh I0 (mcc1){extra_str}"
                            path_pack['i0_calib_enabled'] = False
                            path_pack['i0_energy_shift'] = 0.0

                            # Preserve original raw mcc1 before modifications
                            if 'mcc1' in mcc_data and len(mcc_data['mcc1']) > 0:
                                mcc_data['mcc1_original'] = np.array(mcc_data['mcc1']).copy()
                            
                            # Update mcc1 1D energy series in mcc_data, while preserving 2D spatial variation in mcc_maps['mcc1']
                            mcc_data['mcc1'] = ext_i0_values
                            if 'mcc1' in mcc_maps and mcc_maps['mcc1'] is not None:
                                mcc_maps['mcc1_original'] = mcc_maps['mcc1'].copy()
                                if const_offset_val != 0.0:
                                    if const_op == "Multiply":
                                        mcc_maps['mcc1'] = (mcc_maps['mcc1'] * const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                    elif const_op == "Divide" and const_offset_val != 0.0:
                                        mcc_maps['mcc1'] = (mcc_maps['mcc1'] / const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                    else:
                                        mcc_maps['mcc1'] = (mcc_maps['mcc1'] + const_offset_val).astype(mcc_maps['mcc1'].dtype)
                                    if 'mcc1' in avg_maps and avg_maps['mcc1'] is not None:
                                        avg_maps['mcc1'], avg_map_counts['mcc1'] = _present_sum_and_count(mcc_maps['mcc1'], axis=0)
                                if 'mcc_maps' not in path_pack or not isinstance(path_pack['mcc_maps'], dict):
                                    path_pack['mcc_maps'] = mcc_maps.copy()
                                else:
                                    path_pack['mcc_maps']['mcc1'] = mcc_maps['mcc1']
                            if 'mcc_data' not in path_pack or not isinstance(path_pack['mcc_data'], dict):
                                path_pack['mcc_data'] = mcc_data.copy()
                            else:
                                path_pack['mcc_data']['mcc1'] = ext_i0_values

                            if const_offset_val != 0.0:
                                console_log("\n" + "=" * 70)
                                if const_op == "Multiply":
                                    console_log(f"  [I0 CONFIGURATION] A constant was multiplied with Au Mesh I0 (mcc1): *{const_offset_val:.4g}")
                                    console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original * ({const_offset_val:.4g})")
                                elif const_op == "Divide":
                                    console_log(f"  [I0 CONFIGURATION] Au Mesh I0 (mcc1) was divided by a constant: /{const_offset_val:.4g}")
                                    console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original / ({const_offset_val:.4g})")
                                else:
                                    console_log(f"  [I0 CONFIGURATION] A constant was added to Au Mesh I0 (mcc1): {const_offset_val:+.4g}")
                                    console_log(f"  [I0 CONFIGURATION] Formula: I0_modified = I0_original + ({const_offset_val:+.4g})")
                                console_log(f"  [I0 CONFIGURATION] Normalization Source: {i0_source}")
                                console_log("=" * 70 + "\n")
                            else:
                                console_log(f"\n  [I0 CONFIGURATION] Normalization Source: {i0_source}\n")
            except Exception as e:
                print(f"Error previewing internal I0: {type(e).__name__}: {e}")
                traceback.print_exc()
        elif use_internal and path_pack.get('legacy_format'):
            i0_source = "None (Raw Only)"
            print("  [I0] Legacy embedded I0 is not yet available for normalization; showing raw signals.")

        # Save selection to path_pack for downstream modules (e.g. save_pymca_stack_h5, PCA, clustering)
        if ext_i0_values is not None and np.any(~np.isfinite(ext_i0_values) | (ext_i0_values == 0)):
            print("  [Warning] I0 contains missing or zero values; normalized results at those energies will be NaN.")
        path_pack['ext_i0_values'] = ext_i0_values
        path_pack['i0_source'] = i0_source
        path_pack['channel_roi'] = channel_roi
        path_pack['xrf_roi'] = xrf_roi
        path_pack['mcc_data'] = mcc_data
        path_pack['mcc_maps'] = mcc_maps

        # 3. Class Instantiation (Fresh State)
        sync = Synchronizer(all_energies, representative_energy, map_roi, use_color=use_color, use_full_metadata=use_full_metadata, calibrated_energies=calibrated_energies, channel_roi=channel_roi, xrf_roi=xrf_roi, auto_element_roi=auto_element_roi, element=detected_element, edge=detected_edge, n_sigma=n_sigma)
        if histogram_scope in ('full', 'roi', 'both'):
            sync.hist_scope = histogram_scope
        
        # Load initial calibration state from path_pack if set by dialog
        sync.i0_calib_enabled = path_pack.get('i0_calib_enabled', False)
        sync.i0_energy_shift = path_pack.get('i0_energy_shift', 0.0)
        sync.auto_element_roi_info = path_pack.get('auto_element_roi_info')
        
        context = {
            'path_pack': path_pack, 'x_coords': x_coords, 'y_coords': y_coords,
            'x_trim': x_trim, 'y_trim': y_trim, 'save_dir': save_dir,
            'scan_name': scan_name, 'sample_name': sample_name, 'project_name': path_pack.get('project', 'N/A'),
            'channel_roi': channel_roi, 'xrf_roi': xrf_roi, 'detector_names': detector_names,
            'avg_maps': avg_maps, 'avg_map_counts': avg_map_counts, 'stack_maps': stack_maps, 'roll_shift': roll_shift,
            'calibrated_energies': calibrated_energies, 'summary_data': summary_data,
            'avg_dependence': avg_dependence, 'mcc_channels': mcc_channels, 
            'mcc_data': mcc_data, 'mcc_maps': mcc_maps, 'show_markers': show_markers,
            'ext_i0_values': ext_i0_values, 'i0_source': i0_source,
            'notebook': notebook,
            'i0_const_offset': path_pack.get('i0_const_offset', 0.0),
            'i0_const_op': path_pack.get('i0_const_op', 'Add'),
            'ext_i0_df': context_ext_i0_df if use_ext else None,
            'ext_i0_cols': context_ext_i0_cols if use_ext else None,
            'ext_i0_raw_xy': context_ext_i0_raw_xy if use_ext else None,
            'auto_element_roi': auto_element_roi,
            'detected_element': detected_element,
            'detected_edge': detected_edge,
            'n_sigma': n_sigma,
            'as_scatter_plot': as_scatter_plot
        }
        context['_average_map_roi'] = _image_roi_state(sync, context)

        for det in detector_names:
            row = DashboardRow(det, sync, context)
            row.load_rep_data(); row.plot()
            sync.dashboards.append(row)
        
        # Add MCC mapping rows
        for ch in (mcc_to_map or []):
            name = f'mcc{ch}'
            row = DashboardRow(name, sync, context)
            row.load_rep_data(); row.plot()
            sync.dashboards.append(row)
        
        try:
            summary = SummaryDashboard(sync, context)
            summary.plot()
            sync.summary_dash = summary
        except Exception as e_sum:
            print(f"  [ERROR] Failed to plot SummaryDashboard: {e_sum}", flush=True)
            traceback.print_exc()
        
        if save_images:
            summary.save_all_images()
        if output_csv:
            summary.save_summary_csv(None)
        
        # Register in global scope
        _GLOBAL_SUMMARY_DASH = summary
        _GLOBAL_SYNC_OBJ = sync

        # 8. Decoupled Progress Widget and Control Buttons
        sync.status_widget = widgets.Label(value="[ROI ENGINE v2.6 Ready] Dashboard Active.")
        
        btn_refresh = widgets.Button(description="REFRESH PLOTS", button_style='success', tooltip='Force a full re-calculation of all spectra')
        btn_refresh.on_click(sync.force_global_refresh)
        
        ipfy_chk = widgets.Checkbox(value=False, description='IPFY Mode (Invert for PCA)', indent=False)
        def on_ipfy_change(change): 
            sync.ipfy_mode = change['new']
            if sync.summary_dash:
                sync.summary_dash.update_plots(sync.current_roi, sync.current_poly, sync.mode)
        ipfy_chk.observe(on_ipfy_change, names='value')

        # Export / Save Buttons for reliable one-click export in Jupyter notebooks
        btn_save_xanes = widgets.Button(description="💾 Save XANES (CSV)", button_style='warning', tooltip='Export active ROI XANES spectra CSV',
                                       layout=widgets.Layout(width='220px', flex='0 0 auto'))
        btn_save_xrd = widgets.Button(description="💾 Save XRF (CSV)", button_style='info', tooltip='Export active ROI Consolidated XRF/XRD spectra CSV',
                                     layout=widgets.Layout(width='220px', flex='0 0 auto'))
        btn_save_imgs = widgets.Button(description="🖼️ Save All Images", button_style='primary', tooltip='Export all detector energy maps, average maps (PNG/TIFF), and standalone histograms',
                                      layout=widgets.Layout(width='220px', flex='0 0 auto'))
        btn_save_pm4d = widgets.Button(description="📦 Save 4D XRF (PyMca)", button_style='success', tooltip='Save 4D HDF5 stack for elemental analysis in PyMca',
                                      layout=widgets.Layout(width='220px', flex='0 0 auto'))
        btn_save_pm3d = widgets.Button(description="📊 Save 3D XANES (PCA)", button_style='info', tooltip='Choose raw or I0-normalized XANES for the PCA/CA HDF5 export',
                                      layout=widgets.Layout(width='220px', flex='0 0 auto'))

        def _on_save_xanes(b):
            if sync.summary_dash:
                sync.summary_dash.request_xanes_export(b)
        btn_save_xanes.on_click(_on_save_xanes)

        def _on_save_xrd(b):
            if sync.summary_dash:
                sync.summary_dash.save_consolidated_xrd_spectrum(None)
        btn_save_xrd.on_click(_on_save_xrd)

        def _on_save_imgs(b):
            if sync.summary_dash:
                sync.summary_dash.request_image_export(None)
        btn_save_imgs.on_click(_on_save_imgs)

        def _on_save_pm4d(b):
            if sync.summary_dash:
                sync.summary_dash.save_pymca_4d_stack_call(None)
        btn_save_pm4d.on_click(_on_save_pm4d)

        def _on_save_pm3d(b):
            if sync.summary_dash:
                sync.summary_dash.save_pymca_stack_call(None)
        btn_save_pm3d.on_click(_on_save_pm3d)

        single_map_notebook = notebook and len(all_energies) == 1
        top_controls = [sync.status_widget, btn_refresh]
        export_buttons = [btn_save_xrd, btn_save_imgs]
        stack_buttons = [btn_save_pm4d]
        export_panels = [summary.image_export_panel]
        view_buttons = []
        if notebook:
            roi_button = widgets.Button(
                description='Switch to Polygon' if sync.mode == 'rect' else 'Switch to Rectangle',
                layout=widgets.Layout(width='220px', flex='0 0 auto'),
            )
            color_button = widgets.Button(
                description='Switch to Gray' if sync.use_color else 'Switch to Color',
                layout=widgets.Layout(width='220px', flex='0 0 auto'),
            )

            def on_roi_mode_click(button):
                summary.toggle_selection_mode(None)
                button.description = 'Switch to Polygon' if sync.mode == 'rect' else 'Switch to Rectangle'

            def on_color_click(button):
                summary.toggle_theme(None)
                button.description = 'Switch to Gray' if sync.use_color else 'Switch to Color'

            roi_button.on_click(on_roi_mode_click)
            color_button.on_click(on_color_click)
            view_buttons = [roi_button, color_button]
        if not single_map_notebook:
            top_controls.append(ipfy_chk)
            export_buttons = [btn_save_xanes, *export_buttons]
            stack_buttons.insert(0, btn_save_pm3d)
            export_panels.append(summary.xanes_export_panel)
            export_panels.append(summary.pca_export_panel)

        top_controls_row = widgets.HBox(top_controls, layout=widgets.Layout(align_items='center', flex_flow='row wrap'))
        save_controls_row = widgets.HBox(
            [widgets.HTML(
                "<b style='color: #222;'>Export:</b>",
                layout=widgets.Layout(width='60px', flex='0 0 auto', margin='0'),
            ), *export_buttons],
            layout=widgets.Layout(margin='6px 0 4px 0', align_items='center', flex_flow='row nowrap'),
        )
        stack_controls_row = widgets.HBox(
            stack_buttons, layout=widgets.Layout(align_items='center', flex_flow='row nowrap', padding='0 0 0 60px'),
        )
        export_rows = [save_controls_row, stack_controls_row]
        if view_buttons:
            export_rows.append(widgets.HBox(
                view_buttons, layout=widgets.Layout(align_items='center', flex_flow='row nowrap', padding='0 0 0 60px'),
            ))
        controls = widgets.VBox([top_controls_row])
        export_controls = widgets.VBox([*export_rows, *export_panels])

        # 9. Decoupled & Synced Energy Sliders
        all_energy_sliders = []
        all_energy_labels = []
        sync.energy_sliders = all_energy_sliders
        sync.energy_labels = all_energy_labels
        _updating_energy_sliders = False

        def create_energy_slider_bar(description='Select Image Energy for Display:'):
            sld = widgets.IntSlider(
                value=sync.energy_idx,
                min=0,
                max=len(all_energies) - 1,
                step=1,
                description=description,
                continuous_update=False,
                layout=widgets.Layout(width='750px'),
                style={'description_width': 'initial', 'handle_color': 'yellow'}
            )
            lbl = widgets.Button(
                description=f"{sync.calibrated_energies[sync.energy_idx]:.2f} eV", 
                button_style='warning', 
                layout=widgets.Layout(width='120px')
            )
            
            all_energy_sliders.append(sld)
            all_energy_labels.append(lbl)
            
            def _on_sld_change(change):
                nonlocal _updating_energy_sliders
                if _updating_energy_sliders:
                    return
                new_idx = change['new']
                _updating_energy_sliders = True
                try:
                    for s in all_energy_sliders:
                        if s.value != new_idx:
                            s.value = new_idx
                    for l in all_energy_labels:
                        l.description = f"{sync.calibrated_energies[new_idx]:.2f} eV"
                    if sync.energy_idx != new_idx:
                        sync.broadcast_energy(new_idx)
                finally:
                    _updating_energy_sliders = False
                    
            sld.observe(_on_sld_change, names='value')
            return widgets.HBox([sld, lbl], layout=widgets.Layout(align_items='center', margin='2px 0px'))

        top_energy_bar = create_energy_slider_bar('Select Image Energy for Display:')
        
        # 10. Global Contrast Slider
        contrast_slider = widgets.FloatRangeSlider(
            value=[0.0, 100.0], min=0.0, max=100.0, step=0.1,
            description='Image Contrast %:',
            layout=widgets.Layout(width='520px'),
            style={'description_width': 'initial', 'handle_color': 'cyan'}
        )
        
        def on_contrast_change(change):
            sync.broadcast_contrast(change['new'])
        
        contrast_slider.observe(on_contrast_change, names='value')

        has_scatter_maps = any(d.scatter_size_updaters for d in sync.dashboards)
        point_size_slider = widgets.FloatSlider(
            value=sync.point_size_scale, min=0.25, max=2.0, step=0.05,
            description='Point Size:', continuous_update=False,
            disabled=not has_scatter_maps,
            tooltip='Square marker side length relative to automatic sizing; larger points may overlap.',
            layout=widgets.Layout(width='350px'), style={'description_width': 'initial'},
        )
        point_size_slider.observe(lambda change: sync.broadcast_point_size(change['new']), names='value')
        point_size_hbox = widgets.HBox([
            point_size_slider,
            widgets.HTML("1.0 = automatic size; applies to scatter maps and saved images."),
        ], layout=widgets.Layout(align_items='center', flex_flow='row wrap'))

        # 11. Log Scale Checkboxes
        log_toggle = widgets.Checkbox(value=False, description='Use Log Scale (Images)', indent=False)
        log_toggle.observe(lambda c: sync.broadcast_log(c['new']), names='value')

        log_spec_toggle = widgets.Checkbox(value=False, description='Use Log Scale (Spectra)', indent=False)
        log_spec_toggle.observe(lambda c: sync.broadcast_log_spec(c['new']), names='value')

        hist_scope_dropdown = widgets.Dropdown(
            options=[('Full Map', 'full'), ('Spatial ROI', 'roi'), ('Both (Overlay)', 'both')],
            value=sync.hist_scope,
            description='Hist Scope:',
            layout=widgets.Layout(width='200px'),
            style={'description_width': 'initial'}
        )
        hist_scope_dropdown.observe(lambda c: sync.broadcast_hist_scope(c['new']), names='value')

        # New: ROI Limits numeric inputs
        roi_start_input = widgets.FloatText(value=round(sync.energy_roi[0], 2) if sync.use_sdd_calib else round(sync.channel_roi[0] * 10.0, 2), 
                                            description='ROI Start (eV):', 
                                            layout=widgets.Layout(width='180px'))
        roi_end_input = widgets.FloatText(value=round(sync.energy_roi[1], 2) if sync.use_sdd_calib else round(sync.channel_roi[1] * 10.0, 2), 
                                          description='ROI End (eV):', 
                                          layout=widgets.Layout(width='180px'))
        
        sync.roi_start_widget = roi_start_input
        sync.roi_end_widget = roi_end_input
        
        def on_roi_input_change(change):
            if sync.is_syncing: return
            start_val = roi_start_input.value
            end_val = roi_end_input.value
            if start_val is None or end_val is None: return
            
            if sync.use_sdd_calib:
                # Energy ROI (can be Float)
                sync.broadcast_energy_roi(None, (start_val, end_val))
            else:
                # Channel ROI (must be Int, converted from approx eV)
                x1 = int(np.clip(start_val / 10.0, 0, 255))
                x2 = int(np.clip(end_val / 10.0, 0, 256))
                if x1 == x2:
                    if x1 < 256: x2 = x1 + 1
                    else: x1 = x1 - 1
                x1, x2 = sorted([x1, x2])
                sync.broadcast_channel_roi(None, (x1, x2))
                
        roi_start_input.observe(on_roi_input_change, names='value')
        roi_end_input.observe(on_roi_input_change, names='value')

        contrast_hbox = widgets.HBox([contrast_slider, log_toggle, log_spec_toggle, hist_scope_dropdown])
        calib_hbox = widgets.HBox([
            widgets.Label("Calibration Toggles:", layout=widgets.Layout(width='200px')),
            widgets.Checkbox(value=sync.i0_calib_enabled, description='Enable I0 Shift', indent=False),
            widgets.FloatText(value=sync.i0_energy_shift, description='I0 Shift (eV):', layout=widgets.Layout(width='180px')),
            widgets.Label("|", layout=widgets.Layout(width='20px')),
            widgets.Checkbox(value=sync.use_sdd_calib, description='Enable  SDD Energy Calibration (run_calibration() script must have been run in order for this to take effect)', indent=False, tooltip='Sync ROIs by Energy instead of Channels', disabled=bool(path_pack.get('legacy_format'))),
        ])
        # Element emission line selection and Gaussian fit
        line_options = [(f"{symbol.capitalize()}-{edge} ({energy:.1f} eV)", (symbol, edge))
                        for (symbol, edge), energy in sorted(
                            elem_roi_utils.ELEMENT_EMISSION_LINES.items(), key=lambda item: item[1])]
        initial_line = ((sync.detected_element.upper(), sync.detected_edge)
                        if sync.detected_element and sync.detected_edge else None)
        if initial_line not in [value for _, value in line_options]:
            initial_line = None
        element_line = widgets.Dropdown(
            options=[("Select an emission line", None)] + line_options,
            value=initial_line, description="Element:",
            tooltip="Select the XRF emission line to fit for the displayed excitation energy.",
            layout=widgets.Layout(width='250px'))
        sigma_input = widgets.FloatText(
            value=sync.n_sigma, description="ROI ±σ:",
            tooltip="ROI half-width in fitted Gaussian standard deviations.",
            layout=widgets.Layout(width='150px'))
        fit_source = widgets.Dropdown(
            options=[("All available SDDs", "combined")] + [(det, det) for det in detector_names],
            value="combined", description="ROI source:",
            tooltip="Choose which fit sets the shared ROI for all detector maps.",
            layout=widgets.Layout(width='220px'), style={'description_width': 'initial'})
        btn_fit_element = widgets.Button(
            description="Fit Gaussian ROI",
            button_style='info', 
            tooltip="Fit the selected line using the displayed energy and selected map area.",
            disabled=bool(path_pack.get('legacy_format')),
            layout=widgets.Layout(width='180px')
        )
        sync.btn_fit_element = btn_fit_element
        fit_image = widgets.Image(format="png", layout=widgets.Layout(display='none', max_width='900px'))
        sync.element_fit_image = fit_image
        
        initial_fit_info = path_pack.get('auto_element_roi_info')
        init_lbl_val = ""
        if initial_fit_info and 'fit_details' in initial_fit_info:
            f = initial_fit_info['fit_details']
            fit_status = "Gaussian" if f.get('fit_success') else "Fallback; Gaussian failed"
            init_lbl_val = f"{fit_status}: {f['peak_center_ev']:.1f} eV | FWHM: {f['fwhm_ev']:.1f} eV (+/- {sync.n_sigma:.1f} sigma)"
        elif sync.detected_element:
            init_lbl_val = f"Element: {sync.detected_element}" + (f" ({sync.detected_edge}-edge)" if sync.detected_edge else "")
            
        auto_roi_lbl = widgets.Label(value=init_lbl_val, layout=widgets.Layout(margin='0 0 0 10px'))
        sync.auto_roi_label = auto_roi_lbl

        roi_hbox = widgets.HBox([
            widgets.Label("Spectral ROI Limits:", layout=widgets.Layout(width='200px')),
            roi_start_input,
            roi_end_input,
        ])
        element_hbox = widgets.HBox([
            widgets.Label("XRF Element Fit:", layout=widgets.Layout(width='200px')),
            element_line,
            sigma_input,
            fit_source,
            btn_fit_element,
            auto_roi_lbl,
        ], layout=widgets.Layout(flex_flow='row wrap'))
        deconv_hbox = widgets.HBox([
            widgets.Label("Deconvolution (Live):", layout=widgets.Layout(width='200px')),
            widgets.Checkbox(value=sync.use_deconv, description='Enable Deconv', indent=False),
            widgets.Dropdown(options=[('Richardson-Lucy', 'lucy'), ('Wiener Filter', 'wiener')], value=sync.deconv_type, layout=widgets.Layout(width='150px')),
            widgets.FloatSlider(value=sync.deconv_fwhm_um, min=0.5, max=50.0, step=0.5, description='PSF FWHM (µm):', layout=widgets.Layout(width='300px'), style={'description_width': 'initial'}, continuous_update=False),
            widgets.IntSlider(value=sync.deconv_iterations, min=5, max=100, step=1, description='Iterations:', layout=widgets.Layout(width='250px'), style={'description_width': 'initial'}, continuous_update=False),
        ])

        energy_controls = widgets.VBox([
            top_energy_bar,
            contrast_hbox,
            point_size_hbox,
            calib_hbox,
            roi_hbox,
            element_hbox,
            fit_image,
            deconv_hbox,
        ])
        if single_map_notebook:
            for row in (contrast_hbox, calib_hbox, roi_hbox, deconv_hbox):
                row.layout.flex_flow = 'row wrap'
        
        # Set up I0 & SDD Calibration Observers
        i0_shift_chk = calib_hbox.children[1]
        i0_shift_val = calib_hbox.children[2]
        sdd_cal_chk = calib_hbox.children[4]
        
        def on_fit_element_clicked(b):
            b.disabled = True
            try:
                if element_line.value is None:
                    sync.status_widget.value = "[Auto-ROI Warning] Select an XRF emission line first."
                    return
                symbol, edge = element_line.value
                fit_image.layout.display = 'none'
                res = sync.refit_element_roi(symbol.capitalize(), edge, sigma_input.value, fit_source.value)
                preview = sync.element_fit_previews
                if preview:
                    sources = preview['sources']
                    fig = Figure(figsize=(9, 3.1 * ((len(sources) + 1) // 2)))
                    FigureCanvasAgg(fig)
                    axes = np.asarray(fig.subplots((len(sources) + 1) // 2, 2, squeeze=False)).ravel()
                    for ax, (source, item) in zip(axes, sources.items()):
                        counts, fit = item['counts'], item['fit']
                        if counts is not None:
                            ax.plot(preview['energy'], counts, label="Calibrated spectrum")
                        if fit is not None and fit['fit_success']:
                            ax.plot(preview['energy'], elem_roi_utils.gaussian_with_baseline(
                                preview['energy'], fit['baseline'], fit['amplitude'],
                                fit['peak_center_ev'], fit['sigma_ev']), label="Gaussian + baseline")
                            detail = f"{fit['peak_center_ev']:.1f} eV, FWHM {fit['fwhm_ev']:.1f} eV"
                        else:
                            detail = f"Fit failed: {item['error']}"
                        ax.axvline(preview['theory'], color='gray', linestyle=':', label="Reference emission")
                        if res is not None:
                            ax.axvspan(*sync.energy_roi, color='orange', alpha=0.2, label="Shared ROI")
                        title = "Combined SDDs" if source == "combined" else source.upper()
                        if source == fit_source.value:
                            title += " (ROI source)"
                        ax.set_title(f"{title}: {detail}", fontsize='small')
                        ax.set_xlabel("XRF emission energy (eV)")
                        ax.set_ylabel("Summed counts")
                        ax.legend(fontsize='x-small')
                    for ax in axes[len(sources):]:
                        ax.set_visible(False)
                    fig.suptitle(f"{symbol.capitalize()}-{edge} at {sync.all_energies[sync.energy_idx]:.2f} eV excitation"
                                 "\nRefit after changing the image energy or map selection", fontsize='medium')
                    fig.tight_layout()
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', dpi=100)
                    fit_image.value = buf.getvalue()
                    fit_image.layout.display = ''
                if res is None:
                    auto_roi_lbl.value = "Fit failed; existing ROI retained."
                    return
                fit = res
                auto_roi_lbl.value = (f"Peak: {fit['peak_center_ev']:.1f} eV | "
                                      f"FWHM: {fit['fwhm_ev']:.1f} eV (+/- {sync.n_sigma:.1f} sigma)")
                if sdd_cal_chk.value != sync.use_sdd_calib:
                    sdd_cal_chk.value = sync.use_sdd_calib
                sync.status_widget.value = (f"[Auto-ROI] {symbol.capitalize()}-{edge}: "
                                            f"{sync.energy_roi[0]:.1f}-{sync.energy_roi[1]:.1f} eV. "
                                            "Click REFRESH for Average Map & Summary.")
            finally:
                b.disabled = False
                
        btn_fit_element.on_click(on_fit_element_clicked)
        def on_element_line_changed(change):
            fit_image.layout.display = 'none'
            auto_roi_lbl.value = "Select Fit Gaussian ROI to update the maps."
        element_line.observe(on_element_line_changed, names='value')
        fit_source.observe(on_element_line_changed, names='value')
        
        i0_shift_chk.observe(lambda c: sync.broadcast_i0_calib(enabled=c['new']), names='value')
        i0_shift_val.observe(lambda c: sync.broadcast_i0_calib(shift=c['new']), names='value')
        
        def on_sdd_cal_change(change):
            sync.use_sdd_calib = change['new']
            print(f"  [SDD Calibration] {'ENABLED' if sync.use_sdd_calib else 'DISABLED'}")
            
            # Temporarily set syncing flag to avoid recursive broadcasts during unit toggle
            old_sync = sync.is_syncing
            sync.is_syncing = True
            try:
                # Update the numeric inputs to match the new units
                if sync.use_sdd_calib:
                    roi_start_input.description = "ROI Start (eV):"
                    roi_end_input.description = "ROI End (eV):"
                    roi_start_input.value = round(sync.energy_roi[0], 2)
                    roi_end_input.value = round(sync.energy_roi[1], 2)
                else:
                    roi_start_input.description = "ROI Start (eV):"
                    roi_end_input.description = "ROI End (eV):"
                    roi_start_input.value = round(sync.channel_roi[0] * 10.0, 2)
                    roi_end_input.value = round(sync.channel_roi[1] * 10.0, 2)
            finally:
                sync.is_syncing = old_sync
            
            # Explicitly sync the span selector extents to match the new units
            for d in sync.dashboards:
                if hasattr(d, 'selector_span') and d.selector_span:
                    try:
                        if sync.use_sdd_calib:
                            d.selector_span.extents = sync.energy_roi
                        else:
                            d.selector_span.extents = (sync.channel_roi[0] * 10.0, sync.channel_roi[1] * 10.0)
                    except Exception as e:
                        print(f"  [Warning] Failed to update span selector extents: {e}")
                d.update_spectrum()
                
            if sync.status_widget:
                sync.status_widget.value = f"SDD Calibration {'Enabled (ROI in eV)' if sync.use_sdd_calib else 'Disabled (ROI in Channels)'}."
        
        sdd_cal_chk.observe(on_sdd_cal_change, names='value')

        # Deconvolution Observers
        deconv_enable_chk = deconv_hbox.children[1]
        deconv_type_dropdown = deconv_hbox.children[2]
        deconv_fwhm_slider = deconv_hbox.children[3]
        deconv_iter_slider = deconv_hbox.children[4]
        
        deconv_enable_chk.observe(lambda c: sync.broadcast_deconv(use_deconv=c['new']), names='value')
        deconv_type_dropdown.observe(lambda c: sync.broadcast_deconv(deconv_type=c['new']), names='value')
        deconv_fwhm_slider.observe(lambda c: sync.broadcast_deconv(deconv_fwhm_um=c['new']), names='value')
        deconv_iter_slider.observe(lambda c: sync.broadcast_deconv(deconv_iterations=c['new']), names='value')

        in_jupyter = get_ipython() is not None

        if in_jupyter:
            summary_canvases = []
            map_row_widgets = []
            
            # Place summary dashboard first so it appears above the maps
            if sync.summary_dash and not single_map_notebook:
                try: 
                    sync.summary_dash.fig.canvas.layout.min_width = '748px'
                    sync.summary_dash.fig.canvas.layout.max_width = '100%'
                    sync.summary_dash.fig.canvas.draw_idle()
                except Exception:
                    pass
                summary_canvases.append(sync.summary_dash.fig.canvas)
                
            for d in sync.dashboards:
                try: 
                    if len(all_energies) <= 1:
                        if d.is_mcc:
                            d.fig.canvas.layout.min_width = '720px'
                            d.fig.canvas.layout.max_width = '760px'
                        else:
                            d.fig.canvas.layout.min_width = '1015px'
                            d.fig.canvas.layout.max_width = '1050px'
                    elif d.is_mcc:
                        d.fig.canvas.layout.min_width = '1015px'
                        d.fig.canvas.layout.max_width = '1050px'
                    else:
                        d.fig.canvas.layout.min_width = '1330px'
                        d.fig.canvas.layout.max_width = '1380px'
                except: pass
                try:
                    d.fig.canvas.draw_idle()
                except Exception:
                    pass
                map_row_widgets.append(d.fig.canvas)
            
            # Separate scrollable boxes for independent horizontal scrolling
            summary_scroll_box = widgets.VBox(summary_canvases, layout=widgets.Layout(width='100%', overflow_x='auto'))
            map_scroll_box = widgets.VBox(map_row_widgets, layout=widgets.Layout(width='100%', overflow_x='auto'))
            map_scroll_box.add_class('sgm-map-scroll-box')

            # Top horizontal scrollbar (simple grey slider) to scroll horizontally across maps & XRD spectra without scrolling to the bottom
            top_map_scrollbar = widgets.HTML("""
            <div class="sgm-top-scroll-container" style="margin: 6px 0 2px 0; padding: 4px 6px; background: #f8f9fa; border: 1px solid #ddd; border-radius: 4px;">
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px;">
                    <span style="font-weight: bold; font-size: 12px; color: #222;">
                        Horizontal View Scroll (Detector Images ↔ XRD Spectra)
                    </span>
                    <div>
                        <button type="button" onclick="
                            var root = this.closest('.sgm-top-scroll-container');
                            var top = root ? root.querySelector('.sgm-top-scrollbar') : null;
                            var out = this.closest('.sgm-dashboard, .jp-OutputArea-child, .jp-OutputArea-output, .output_subarea, .output_area, .cell-output, .output') || document;
                            var map = out.querySelector('.sgm-map-scroll-box') || document.querySelector('.sgm-map-scroll-box');
                            if (map) map.scrollLeft = 0;
                            if (top) top.scrollLeft = 0;
                        " style="cursor: pointer; padding: 2px 10px; font-size: 11px; margin-right: 6px; border-radius: 3px; border: 1px solid #bbb; background: #fff; font-weight: 500;">
                            ◄ Show Maps (Left)
                        </button>
                        <button type="button" onclick="
                            var root = this.closest('.sgm-top-scroll-container');
                            var top = root ? root.querySelector('.sgm-top-scrollbar') : null;
                            var out = this.closest('.sgm-dashboard, .jp-OutputArea-child, .jp-OutputArea-output, .output_subarea, .output_area, .cell-output, .output') || document;
                            var map = out.querySelector('.sgm-map-scroll-box') || document.querySelector('.sgm-map-scroll-box');
                            if (map) map.scrollLeft = map.scrollWidth;
                            if (top) top.scrollLeft = top.scrollWidth;
                        " style="cursor: pointer; padding: 2px 10px; font-size: 11px; border-radius: 3px; border: 1px solid #bbb; background: #fff; font-weight: 500;">
                            Show XRD Spectra (Right) ►
                        </button>
                    </div>
                </div>
                <div class="sgm-top-scrollbar" style="width: 100%; overflow-x: auto; overflow-y: hidden; height: 16px;">
                    <div class="sgm-top-scroll-dummy" style="width: 1050px; height: 1px;"></div>
                </div>
            </div>
            <img src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" style="width:0;height:0;opacity:0;position:absolute;pointer-events:none;" onload="(function(imgEl){
                function initSync() {
                    var root = imgEl.previousElementSibling;
                    if (!root) {
                        setTimeout(initSync, 200);
                        return;
                    }
                    var top = root.querySelector('.sgm-top-scrollbar');
                    var dummy = root.querySelector('.sgm-top-scroll-dummy');
                    var out = imgEl.closest('.sgm-dashboard, .jp-OutputArea-child, .jp-OutputArea-output, .output_subarea, .output_area, .cell-output, .output') || document;
                    var map = out.querySelector('.sgm-map-scroll-box') || document.querySelector('.sgm-map-scroll-box');

                    if (!top || !map || !dummy) {
                        setTimeout(initSync, 200);
                        return;
                    }

                    function updateDummy() {
                        if (map && dummy && map.scrollWidth > 0) {
                            dummy.style.width = Math.max(map.scrollWidth, 1050) + 'px';
                        }
                    }
                    updateDummy();

                    if (window.ResizeObserver) {
                        try {
                            new ResizeObserver(updateDummy).observe(map);
                        } catch(e) {}
                    }

                    var tries = 0;
                    var interval = setInterval(function() {
                        updateDummy();
                        tries++;
                        if (tries > 20) clearInterval(interval);
                    }, 500);

                    top.onmouseenter = updateDummy;

                    var syncing = false;
                    top.onscroll = function() {
                        if (syncing) return;
                        syncing = true;
                        var maxTop = top.scrollWidth - top.clientWidth;
                        var maxMap = map.scrollWidth - map.clientWidth;
                        if (maxTop > 0 && maxMap > 0) {
                            map.scrollLeft = (top.scrollLeft / maxTop) * maxMap;
                        } else if (maxTop === 0) {
                            map.scrollLeft = 0;
                        }
                        requestAnimationFrame(function() { syncing = false; });
                    };

                    map.onscroll = function() {
                        if (syncing) return;
                        syncing = true;
                        var maxTop = top.scrollWidth - top.clientWidth;
                        var maxMap = map.scrollWidth - map.clientWidth;
                        if (maxTop > 0 && maxMap > 0) {
                            top.scrollLeft = (map.scrollLeft / maxMap) * maxTop;
                        } else if (maxMap === 0) {
                            top.scrollLeft = 0;
                        }
                        requestAnimationFrame(function() { syncing = false; });
                    };
                }
                initSync();
            })(this);" onerror="this.onload();" />
            """)

            # Create a bottom energy slider bar as well for convenience when scrolled to the end
            bottom_energy_bar = create_energy_slider_bar('Select Image Energy for Display (Bottom):')

            panels = [controls]
            if not single_map_notebook:
                panels.append(summary_scroll_box)
            if notebook:
                panels.append(export_controls)
            panels.extend([energy_controls, top_map_scrollbar, map_scroll_box, bottom_energy_bar])
            if notebook:
                sync.dashboard_widget = widgets.VBox(panels).add_class('sgm-dashboard')
            else:
                for panel in panels:
                    display(panel)
        else:
            plt.show()  # Trigger display in CLI

        plt.ion() # Restore interactive mode
        
        # Keep references alive to prevent garbage collection in Jupyter
        if sync.dashboards:
            sync.dashboards[0].fig._sync_ref = sync 
        return sync
        
    except Exception as e:
        plt.ion() # Safety restore
        print(f"Error in plot_sgm_bsky_data: {e}")
        traceback.print_exc()


def plot_sgm_bsky_data(path_pack, representative_energy=None, channel_roi=(0, 256), xrf_roi=None, auto_element_roi: bool = False, element=None, n_sigma: float = 2.0, roll_shift=0, as_scatter_plot: bool = False, map_roi=None, contrast=None, show_markers: bool = True, output_csv: bool = False, energy_shift=0.0, mcc_channels=None, mcc_to_map=None, x_trim=0.0, y_trim=0.0, save_images: bool = False, fixed_roi: bool = False, use_color: bool = True, use_full_metadata: bool = False, histogram_scope: str = 'full'):
    """Plot a scan; notebooks use inline I0 selection and preview on every OS."""
    if path_pack and path_pack.get('legacy_format'):
        if path_pack.get('scan_type') == 'line scan':
            print("Error: This older SGM scan is a line scan, not a 2D image.", file=sys.stderr)
            return None
        if xrf_roi is not None or element is not None:
            print("Error: Calibrated/element emission ROIs are not yet supported for older SGM dashboards; use channel_roi.", file=sys.stderr)
            return None
        print(f"  [Older SGM] Source: {path_pack.get('h5_file_path', 'N/A')}")
        if path_pack.get('legacy_gridded'):
            print("  [Older SGM] Rendering gridded data as a continuous image (imshow).")
        else:
            print("  [Older SGM] Raw measured positions; not the processed gridded .h5 image.")
        if auto_element_roi:
            print("  [Older SGM] Automatic element ROI is unavailable; using the selected channel ROI.")
            auto_element_roi = False
        if mcc_channels or mcc_to_map:
            print("  [Older SGM] MCC channels are unavailable; showing SDD data only.")
            mcc_channels, mcc_to_map = None, None
        if not np.allclose(path_pack['legacy_emission_axis'], np.arange(256) * 10):
            print("Error: This older SGM emission axis is not supported by the dashboard's channel controls.", file=sys.stderr)
            return None
    notebook = getattr(get_ipython(), "kernel", None) is not None
    plot = _plot_sgm_bsky_data(
        path_pack, representative_energy, channel_roi, xrf_roi, auto_element_roi,
        element, n_sigma, roll_shift, as_scatter_plot, map_roi, contrast, show_markers,
        output_csv, energy_shift, mcc_channels, mcc_to_map, x_trim, y_trim, save_images,
        fixed_roi, use_color, use_full_metadata, histogram_scope, notebook=notebook
    )
    try:
        request = next(plot)
    except StopIteration as finished:
        dashboard = getattr(finished.value, 'dashboard_widget', None)
        if dashboard is not None:
            display(dashboard)
        return finished.value

    preview_box = widgets.VBox()
    output = widgets.Output()
    dashboard_box = widgets.VBox()

    def show_preview(request):
        x, y, label, allow_shift = request
        preview_box.children = (_i0_preview_widget(x, y, label, allow_shift, advance),)

    def advance(result):
        preview_box.children = ()
        with output:
            try:
                plt.ioff()
                show_preview(plot.send(result))
            except StopIteration as finished:
                dashboard = getattr(finished.value, 'dashboard_widget', None)
                if dashboard is not None:
                    dashboard_box.children = (dashboard,)
            except Exception:
                traceback.print_exc()
            finally:
                plt.ion()

    def cancel():
        plot.close()
        preview_box.children = (widgets.HTML("Plotting cancelled."),)

    if request is None:
        scan_dir = path_pack.get('h5_dir')
        if not scan_dir and path_pack.get('h5_file_path'):
            scan_dir = os.path.dirname(os.path.abspath(path_pack['h5_file_path']))
        preview_box.children = (_i0_source_widget(scan_dir, advance, cancel),)
    else:
        show_preview(request)
    display(widgets.VBox([preview_box, output, dashboard_box]))
    plt.ion()
    return None


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("h5", help="HDF5 file path")
    parser.add_argument("--energy", type=float, help="Rep energy (defaults to middle of stack)")
    parser.add_argument("--roi_s", type=int, default=0)
    parser.add_argument("--roi_e", type=int, default=255)
    parser.add_argument("--xrf_roi", type=float, nargs=2, help="Emission energy ROI in eV (min_eV max_eV)")
    parser.add_argument("--auto_element_roi", action="store_true", help="Auto-detect element from file/scan name and fit Gaussian ROI")
    parser.add_argument("--element", type=str, default=None, help="Explicit element name (e.g. Si, Fe, O)")
    parser.add_argument("--n_sigma", type=float, default=2.0, help="ROI integration half-width in units of sigma (default 2.0)")
    parser.add_argument("--roll_shift", type=int, default=0)
    parser.add_argument("--x_trim", type=float, default=0.0)
    parser.add_argument("--map_roi", type=float, nargs=4, required=True)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--hist_scope", type=str, choices=['full', 'roi', 'both'], default='full', help="Histogram pixel scope ('full', 'roi', or 'both')")
    parser.add_argument("--minimum_metadata", action="store_false", dest="full_metadata")
    parser.set_defaults(full_metadata=False)
    args = parser.parse_args()
    pp = analyze_sgm_bsky_data(args.h5)
    if pp:
        pp['h5_dir'] = os.path.dirname(args.h5)
        plot_sgm_bsky_data(pp, args.energy, channel_roi=(args.roi_s, args.roi_e), xrf_roi=args.xrf_roi, auto_element_roi=args.auto_element_roi, element=args.element, n_sigma=args.n_sigma, roll_shift=args.roll_shift, x_trim=args.x_trim, map_roi=args.map_roi, save_images=args.save_images, use_full_metadata=args.full_metadata, histogram_scope=args.hist_scope)
