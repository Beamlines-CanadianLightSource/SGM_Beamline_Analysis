# SGM_BSky Data Analysis User Guide

This guide provides an overview of the `SGM_BSky_Data_Analysis.ipynb` notebook and its associated python modules. It outlines the overall workflow, details the purpose of each script, and explains how to interact with the various GUIs that pop up during analysis.

## Overview & Purpose

The `SGM_BSky_Data_Analysis.ipynb` notebook is an end-to-end processing pipeline for Synchrotron XRF and XANES stack data collected at the SGM beamline. It is designed to:
1. Parse and extract metadata, spatial coordinates, and spectral data from raw HDF5 files.
2. Interactively align spatial drift and select spectral ROIs.
3. Explore the 4D hypercube interactively, isolate regions of interest (ROI), and view real-time XANES extraction.
4. Normalize the raw data using `mcc1` reference signals or external I0 standards.
5. Perform Principal Component Analysis (PCA) to extract the most significant spectral variations.
6. Run K-Means Clustering on the PCA scores to spatially map chemical species.
7. Allow interactive merging of these clusters to extract high-quality, averaged XANES spectra.
8. Export the processed stacks into a fully Nexus-compliant 4D HDF5 format for advanced visualization in PyMca.

---

## Quick Start: Running the Notebook

To use the pipeline, we highly recommend running the notebook inside **VS Code** configured to use the project's virtual environment:

1. **Open the Project in VS Code:** Open the cloned repository directory (the root folder containing the notebook files).
2. **Open the Notebook:** Double-click on `SGM_BSky_Data_Analysis.ipynb`.
3. **Select the Kernel:** In the top-right corner of the notebook editor in VS Code, click **"Select Kernel"** -> **"Python Environments"** and choose the virtual environment located at `.venv/Scripts/python` (the project's virtual environment).
4. **Run Cells:** Execute the cells sequentially (using `Shift + Enter`). 

> [!NOTE]
> **Why VS Code + `.venv`?**  
> Running the notebook in VS Code with the local `.venv` environment ensures that all necessary dependencies (including `scikit-image` and standard Matplotlib backends) load correctly. It also handles interactive widgets (like ROI selectors and the deconvolution panel) with much better performance and lower interface lag than standard browser-based Jupyter setups.

For datasets involving multi-quadrant stitching, refer to the example notebook: `SGM_BSky_Data_Analysis-4quad.ipynb`.

**Keep a separate notebook copy:** In VS Code, save the notebook with **Ctrl+S**. In Explorer, right-click the `.ipynb` file, select **Copy**, then right-click the destination folder and select **Paste**. Rename the copy, keeping the `.ipynb` extension. Keeping it in the same folder as the original preserves the notebook's relative paths. Saved cell outputs are copied, but live kernel variables are not: select the kernel and rerun the setup and required analysis cells in the copy.

As you progress through the notebook, various file dialogs and interactive GUIs will pop up. **Keep an eye on your taskbar**, as some pop-ups (especially the Matplotlib/Tkinter windows) might open behind your browser or IDE window.

On a local macOS desktop, file browsing for data loading and calibration uses native Tkinter dialogs; `DISPLAY` and `WAYLAND_DISPLAY` are not required. The selected notebook Python environment must include working Tkinter support. After updating `alignment_utils.py`, restart the notebook kernel and rerun the import cell. Linux/HPC sessions without a display retain the headless path prompt.

---

## Core Modules & GUI Instructions

### 1. `analyze_sgm_bsky_data.py` (Data Loading & Output Routing)
**Purpose:** Reads raw HDF5 beamline files, parses motor positions (X/Y coordinates), extracts energy vectors, reads SDD spectra and MCC scaler channels, and structures everything into a standard `path_pack` dictionary.
- **Single-scan loading on HPC:** Run the notebook's scan-loading cell to open an inline file browser. Navigate to the scan, select the `.h5` file, and click **Select File**. Wait for **Successfully loaded** before running later cells; loading is asynchronous and the scan is stored in `sgm_data`. Desktop notebooks retain the native file chooser. Calling `analyze_sgm_bsky_data()` directly without a path outside the notebook loading cell may still prompt for a path in a headless environment.
- **Older SGM data:** The same loading cell accepts older raw `.nxs` scans and gridded `.h5` maps. For a gridded map in a folder with multiple `.h5` files, choose either the selected image or all maps in that folder as a stack. In the inline browser, choose from **Older SGM** and click **Select File** again. Select only a folder whose maps belong to the same scan; incompatible axes, detectors, or duplicate energies are rejected. Stack maps are interpolated to the common coordinate range of the first energy's grid; points outside that common range are omitted. Raw `.nxs` files are loaded individually. The loader uses recorded incident energy and sample name when present, and reports missing sample metadata rather than guessing it.
- The older SPEC-scan summary reports recorded coordinate bounds in mm, approximate grid spacing in µm, exit slit gap (`data/exit_slit`) in µm, and XPS Z (`data/vaz`) in mm when available, using the same instrument units as Bluesky. For a stack, slit and XPS Z values are shown as `N/A` when they differ or are missing in any image; inspect `sgm_data["legacy_metadata_per_image"]` for values indexed by incident energy.
- Older gridded maps use continuous `imshow` rendering, including when `as_scatter_plot=True`, to avoid gaps and speckles from individual markers. The image has X horizontal and Y vertical, with antialiased display resampling; recorded counts and spectral analysis are unchanged. Dashboard contrast controls still apply.
- Raw `.nxs` scans contain individual measured positions, not the processed image grid; their display can differ from the same-named processed `.h5`. The loader also reads slit gap from `instrument/monochromator/exit_slit/exit_slit` and XPS Z from `instrument/v_aperture/vaz` when these are absent from `data`. To reproduce an existing processed image, select that `.h5` in the usual browser.
- The legacy summary also shows the mirror stripe from the scan entry's `instrument/mirror/stripe` and the recorded SPEC command from `command`, available as `sgm_data["strip"]` and `sgm_data["command"]`. Missing values remain `N/A`; differing stack values are retained in `legacy_metadata_per_image`.
- **SPEC continuous-mesh commands:** For a command such as `cmesh xp 1.244 -3.485 11.8225 yp -0.943 -5.07 412`, the two `xp` numbers are X endpoints in mm and the third is seconds per line. The two `yp` numbers are Y endpoints in mm and the third is the number of scan lines. The command does not specify the number of X pixels.
- **Raw raster gridding:** The raw `.nxs` stores measured positions and a spectrum at each point. A regular image can be created by identifying scan lines and interpolating their measured positions onto a chosen X/Y grid; preserving selectable spectral ROIs requires gridding each emission channel. This is a possible processing approach, **not an implemented conversion or a verified reproduction of the older website's processing**. The choice of grid, interpolation and any filtering remains to be confirmed. Raw scatter plots can show lines or speckles; the clean processed `.h5` image may use different processing. The existing interpolation of multiple *already gridded* `.h5` maps onto a common stack grid is a separate operation.
- **Older SGM limitations:** Dashboard maps use raw SDD signals and channel ROIs; embedded I0 normalization, calibrated/element ROIs, calibrated 4D PyMca export, batch plotting, and stitching are not yet supported. The selected-emission and incident-versus-emission plots use the file's recorded emission axis. Dashboard plots currently require the older file's emission axis to be 0–2550 eV in 10 eV steps. Large gridded SDD files may take time and substantial memory to load.
- **Initial amplifier settings:** The scan summary and `sgm_data['initial_amplifier_settings']` include `TEY`, `I0`, and `PD`, each with `setting` and `sensitivity` from the HDF5 `initial_amplifier_settings` group. Missing fields are shown as `N/A`; these are initial settings and do not establish whether settings changed during acquisition. For example, `sgm_data['initial_amplifier_settings']['TEY']['sensitivity']` gives the recorded TEY sensitivity.
- **Automatic Loki Server Output Redirection (Raw $\to$ Preprocessed):**
  - If data is loaded from a read-only beamline directory containing `\raw\` (e.g. `V:\projects\<project>\raw\<date>\<scan>\...`), all saved outputs (XANES CSVs, XRD CSVs, exported images, and PyMca stacks) are automatically redirected to `V:\projects\<project>\preprocessed\<date>\<scan>\`.
  - Folders are created on-demand when saving (Option A), preventing empty ghost folders on the server.
  - Offline local datasets (e.g. on `C:\` or `D:\`) continue saving in their scan directory as usual.
- **Automatic Date-Dependent SDD Detector Position Mapping (August 12, 2026 Cutoff):**
  - After **August 12, 2026**, the physical positions of the SDD detectors around the sample stage changed (`sdd1`, `sdd3`, and `sdd4` were repositioned, while `sdd2` remained in the same position).
  - `analyze_sgm_bsky_data.py` automatically extracts the scan acquisition date (`YYYY-MM-DD`, `YYYYMMDD`, or `YYMMDD` from HDF5 attributes, stitched `source_files` metadata, or file/directory names) and applies the appropriate detector position labels across all figures, plot legends, saved XANES/XRD CSV headers, PyMca HDF5 attributes, and PCA/Cluster outputs:

| Detector | On or Before Aug 12, 2026 ($\le \text{2026-08-12}$) | After Aug 12, 2026 ($> \text{2026-08-12}$) |
| :--- | :--- | :--- |
| **`sdd1`** | `sdd1 (90, top)` | **`sdd1 (90, side)`** |
| **`sdd2`** | `sdd2 (45, front, in-plane)` | **`sdd2 (45, front, in-plane)`** *(unchanged)* |
| **`sdd3`** | `sdd3 (90, side)` | **`sdd3 (45, front, out of plane)`** |
| **`sdd4`** | `sdd4 (45, front, out-plane)` | **`sdd4 (90, top)`** |

- Changes made here are saved to the `path_pack` and applied to all downstream steps.

### 2. `calibrate_sdd_xrf.py` (Energy Calibration)
**Purpose:** Precisely maps the SDD detector "channels" (0-255) to physical "energy" (eV). This is essential for identifying elements in your XRF spectra and ensuring your XANES plots have an accurate X-axis.

**When to Run:** 
- **Stable Setup:** Energy calibration is typically very stable. You only need to run this tool once every **six months**, provided there have been no major changes to the beamline electronics or detector settings.
- **Precision Work:** For high-precision studies, you may choose to recalibrate for every new set of spectra.

**How to Launch:** 
In a new cell in your Jupyter Notebook, run:
```python
from calibrate_sdd_xrf import run_calibration
run_calibration()
```

**Using the Interactive Calibration GUI:**
1. **Load a Standard:** Click the single **Load Standard Scan** button to load a known material (e.g., AlPO4 for Al and P, or MgO for Mg and O). **Browser: Auto** opens a native file chooser when the kernel has desktop GUI support, or an inline browser otherwise. Choose **Inline** to browse inside the notebook even on a laptop, or **Desktop** to request the native chooser (desktop/Tkinter access is required). Only one browser is shown at a time. The inline browser lists files accessible to the kernel; available beamline folders are preferred, with local folders as a fallback. It does not upload files from the laptop to HPC.
2. **Adjust Sensitivity Sliders:**
   - **Threshold:** This is a height filter. A value of 0.1 means the tool will only label peaks that are at least 10% as tall as the strongest peak in the spectrum. Lower this to find weak signals (like Boron or Carbon).
   - **Distance:** This sets the minimum horizontal space (in channels) between peaks. Use this to prevent the tool from misidentifying noise or "bumps" on the side of a large peak as separate elements.
3. **Select Number of Points:** Choose **2, 3, or 4 points** for your fit. Using more points (e.g., C, O, and Al together) creates a more robust calibration line across the entire energy range.
   The existing calibration dropdown choices use the same emission-line reference energies as the plotting tools (for example, Fe-L is 705.0 eV). Choose **Custom** or edit the energy field to use a different reference. Existing saved calibrations are unchanged until you recalculate and save them.
4. **Assign Peaks:** 
   - The tool labels every detected peak with an **ID** (e.g., ID:0, ID:1) on the plot.
   - For each detector, use the dropdowns to match an **ID** to your target energy (e.g., "Assign ID:1 to Al-K").
   - If a peak isn't detected automatically, select **"Manual"** and type the channel number directly.
5. **Save:** Click **Calculate & Save**. The tool performs a linear regression and updates your global calibration file.

### 2.1 `stitching_utils.py` (Multi-Quadrant Maps)
**Purpose:** Used when a sample is too large to fit in a single scan and was collected as 4 overlapping "quadrants" (SW, SE, NE, NW). This tool joins them into a single, seamless master map. 

**Example Workflow:** For a hands-on example of this process, use the `SGM_BSky_Data_Analysis-4quad.ipynb` notebook.
**User Interaction:**
- **Interactive Trimming (`interactive_stitching_trim`):** A specialized widget that displays all selected quadrants on a single plot.
  
> [!WARNING]
> **Mandatory Trimming for Hexapod Overshoots**  
> When the SGM beamline scans a map, the hexapod stage physically overshoots the target area on the left and right edges to accelerate and decelerate. The data recorded during these turnarounds contains stretched coordinates and noise. **You must use the Left and Right sliders to trim off these edges (usually about 0.1mm on both sides needs to be trimmed) before stitching.** If you do not trim the maps, the overshoot regions will physically overlap with adjacent maps, creating massive noise, artifacts, and distorting the aspect ratio of the final stitched image.

- **Handling Missing Quadrants:** If you only have 2 or 3 quadrants, you can explicitly skip a slot by clicking **Cancel** in the file selection dialog for that quadrant. The tool will handle the gap automatically.
- **Duplicate Prevention:** A warning will appear if you select the same file for multiple quadrants. Avoid this, as it causes spatial data overlap and visualization artifacts.
- **Automatic Gap Masking:** The tool automatically masks empty space between quadrants or staggered L-shaped tiles (even for wide stitched maps $>500$ pixels across). This prevents Delaunay triangulation (`as_scatter_plot=False`) from stretching triangles across missing areas in the dashboard and alignment tools.
- **Asymmetric Sliders (`0.001 mm` / `1 µm` Precision):** Use the **Left, Right, Top, Bottom** sliders for each quadrant (labeled Map 1, Map 2, etc.) with `0.001 mm` resolution to remove bad edge data caused by stage acceleration or to eliminate overlaps without over-trimming seam boundaries (`calculate_initial_zero_overlap_trims` automatically leaves a half-pixel shared boundary so `interactive_rgb_overlay` renders seamless joints without white gap lines).
- **Staggered / Non-Aligned Tile Trimming Modes:** When stitching maps that are staggered in $Y$ (top/bottom not aligned) or $X$ (left/right not aligned), only part of an edge physically overlaps its neighbor:
  - **Trim Scope Toggle (`Overlap-Only (L-shape)` vs. `Full Edge (Box)`):**
    - **`Overlap-Only (L-shape)`:** Trims *only* the spatial segment where a neighboring map actually overlaps, preserving the non-overlapping top/bottom or left/right extensions of each tile.
    - **`Full Edge (Box)` (Default):** Trims the entire straight edge of the tile across its full span.
  - **`Align Flush Bounds` Button:** Automatically calculates and sets the Top/Bottom (or Left/Right) sliders across a row or column so all tiles share a common flush rectangular bounding edge.
- **Contrast Control:** Includes a dedicated contrast slider to help you see fine details while aligning the boundaries.
- **Data Preservation:** The stitched dataset now preserves all 4 MCC reference channels (`mcc1` through `mcc4`), ensuring complete metadata for normalization.
- **Bake Stitched Map:** Once the maps join perfectly without visible "seams" or overshoots, click this button to generate a new master HDF5 file and data directory. The resulting "baked" map is fully compatible with the rest of the pipeline.
  - **Names:** Single-energy results use the source map names and one energy rounded to one decimal, for example `Stitched_BSC_40_N_BSC_40_S_450.0eV` for both the folder and HDF5 file. Multi-energy results retain all energy steps. Original names and energies remain in the data and stitching metadata.
  - **Save destination:** On desktop and JupyterHub/HPC, **Bake Stitched Image** opens a folder selector before saving. It starts at the preprocessed destination derived from the first selected HDF5 file, but you can navigate with **Up** and **Open Selected Folder** or enter a different path in **Folder**. Optionally enter a **New subfolder** name. **Save and Bake** creates missing folders and starts stitching; **Cancel** returns to trimming without writing anything. A selected `raw` path is still redirected to its matching `preprocessed` path, shown under **Save under**. The stitched dataset retains its own automatically named folder inside your chosen destination.
  - **Rebaking a distorted stitch:** If an older bake picked up detector data from a previous stitched output nested under a source scan, rerun stitching from the original HDF5 tiles. Replotting the old stitched HDF5 cannot replace detector rows already written to disk.

### 2.2 `sf.py` (Scattering Factors & Compound Optical Density Correction)
**Purpose:** Calculates anomalous atomic scattering factors ($f_1, f_2$), attenuation lengths, and X-ray Optical Density ($\text{OD}$) for any chemical compound using the Henke database (`henke.xdr`).
- **Core Functionality:** Given a compound formula (e.g., `BN`, `SiO2`, `Al2O3`), photon energy grid (eV), density $\rho$ ($\text{g/cm}^3$), and sample thickness $t$ ($\mu\text{m}$), `sf.py` computes:
  $$\text{OD}(E) = \mu(E) \cdot \rho \cdot t$$
- **Primary Use Case:** Modifying raw or reference $I_0$ signals by dividing out the compound's absorption profile ($I_{0,\text{modified}} = I_{0,\text{raw}} / \text{OD}$) to isolate true sample absorption edges during normalization.

### 3. `plot_sgm_bsky_data.py` (The Main Interactive Dashboard)
**Purpose:** This is the most critical component of the notebook. It acts as the "Command Center" where you visually explore the 4D hypercube, correlate spatial maps with XANES spectra, and manage normalization.

**Dashboard Layout:**
The dashboard is organized vertically to provide immediate access to global spectra and seamless spatial map exploration without excessive scrolling:
1. **Control Bar:** Features the global `REFRESH PLOTS` button, `IPFY Normalization` toggle, and status indicators.
2. **Summary Dashboard (XRD / XANES Spectra):** Plots the extracted XANES spectra (Energy vs Intensity) for the selected spatial ROI across all detectors, with its own horizontal scrollbar right below it.
3. **Settings & Calibration Controls:**
   - **Image Energy Selector (Top):** `Select Image Energy for Display:` slider and calibrated energy button.
   - **Image Contrast % & Log Toggles:** Global contrast percentile slider (`[0.0, 100.0]`), `Use Log Scale (Images)`, and `Use Log Scale (Spectra)`.
   - **Hist Scope Dropdown:** Choose the pixel population for intensity distribution histograms across both MCC and SDD rows:
     - `Full Map` (default): Computes statistics and distribution over all valid pixels of the active map.
     - `Spatial ROI`: Restricts histogram and statistics exclusively to pixels inside the currently drawn spatial rectangle or polygon ROI.
     - `Both (Overlay)`: Overlays both Full Map (skyblue) and Spatial ROI (coral) histograms onto aligned bins with comparative Mean and Median reference lines.
   - **Calibration Toggles:** `Enable I0 Shift` with numerical shift input (eV), and `Enable SDD Energy Calibration`.
   - **Spectral ROI Limits:** Numerical inputs for `ROI Start (eV)` and `ROI End (eV)`.
   - **XRF Element Fit:** Select an emission line and click `Fit Gaussian ROI`. This is available for both maps and stacks.
   - **Deconvolution (Live):** PSF FWHM and iterations controls for deblurring.
4. **Top Horizontal View Scrollbar:** A dedicated horizontal scrollbar ("simple grey slider") located directly above the detector images with quick buttons (`◄ Show Maps` / `Show XRD Spectra ►`). This lets you slide between the maps (left) and the XRD emission spectra (right) without scrolling down to the bottom of the page.
5. **Detector & MCC Rows (`sdd1` to `sdd4`, `mcc1` Au Mesh $I_0$, & `mcc4` TEY):**
   - **Multi-Energy Stack Mode (`len(all_energies) > 1`):** SDD rows display a 4-panel layout: `[Energy Map, Stack Average, XRD Emission Spectrum, Pixel Intensity Histogram]`. MCC rows display a 3-panel layout: `[Energy Map, Stack Average, Pixel Intensity Histogram]`.
   - **Single-Energy Map / Image Mode (`len(all_energies) <= 1`):** When plotting a single map/image, the redundant `Stack Average` panel is automatically omitted: SDD rows display a 3-panel layout `[Energy Map, XRD Emission Spectrum, Pixel Intensity Histogram]`, and MCC rows display a clean 2-panel layout `[Energy Map, Pixel Intensity Histogram]`. Furthermore, the top control bar automatically hides XANES-specific buttons (**Save XANES Spectra**, **Save XANES Spectra for PCA/CA**) and the **Average `sdd1..sdd4`** checkboxes.
     In notebooks, look directly above the maps for **Save All Images**, the **Polygon/Rectangle** and **Gray/Color** switches, **Image Contrast %**, and **Deconvolution (Live)**. These controls are available even though there is no XANES figure.
   - **Pixel Intensity Distribution Histogram (MCC & SDD Rows):** Every row features a 50-bin **Pixel Intensity Distribution Histogram** reflecting strictly valid pixels of the scanned area (ignoring empty whitespace in stitched scans). It includes:
     - Vertical dashed line for **Average / Mean** intensity
     - Shaded band for **Standard Deviation ($\pm 1\sigma$)**
     - Vertical dotted line for **Median** intensity
     - Total **Pixel Count ($N$)**
     - Dynamic updates when changing the **Hist Scope** (`Full Map`, `Spatial ROI`, or `Both (Overlay)`) or drawing/moving a spatial ROI.
   - **Automatic Date-Dependent SDD Position Labels:** Because the physical positions of the SDD detectors changed after **August 12, 2026**, the pipeline automatically detects the scan date (`YYYY-MM-DD` / `YYMMDD` from HDF5 metadata or file paths) and labels all figure titles, legends, exported CSV headers, and HDF5 datasets accordingly:
     - **On or Before Aug 12, 2026 ($\le \text{2026-08-12}$):** `sdd1 (90, top)`, `sdd2 (45, front, in-plane)`, `sdd3 (90, side)`, `sdd4 (45, front, out-plane)`
     - **After Aug 12, 2026 ($> \text{2026-08-12}$):** `sdd1 (90, side)`, `sdd2 (45, front, in-plane)`, `sdd3 (45, front, out of plane)`, `sdd4 (90, top)`
6. **Bottom Controls:** The native bottom horizontal scrollbar directly above the `Select Image Energy for Display (Bottom):` slider.

**How to Use the Interactive Features:**
1. **Horizontal Scrolling (Viewing Maps vs. XRD Spectra):**
   - The figures have been scaled down by ~30% (~1015–1050px width), fitting standard screens much more comfortably.
   - **Top Horizontal Scrollbar:** Located immediately above the SDD1 row, you can drag the grey scrollbar or click `◄ Show Maps (Left)` / `Show XRD Spectra (Right) ►` to slide smoothly between the images and spectra right at the top without scrolling to the bottom.
   - **Bottom Horizontal Scrollbar:** Located directly above the bottom energy selector, fully synchronized with the top scrollbar.
2. **Navigating Excitation Energy:**
   - Synchronized energy sliders are located both in the settings panel above the images (`Select Image Energy for Display:`) and at the very bottom of the dashboard (`Select Image Energy for Display (Bottom):`).
   - Moving either slider (or clicking on the summary plot) updates all detectors and maps in real time.
2. **Spatial ROI Selection (Map to Spectrum):** 
   - By default, the rectangle covers the entire scanned map after `x_trim` and `y_trim`; it does not detect the physical edge of the sample. Supply `map_roi=[x1, x2, y1, y2]` to start with a smaller selection instead. This initial ROI is also used for automatic element ROI fitting and the initial spectra.
   - Click and drag a rectangle on any map (left or middle panels) to select a spatial Region of Interest (ROI). 
   - Alternatively, click the "Switch to Polygon" button at the bottom to draw custom freehand shapes.
   - *Result:* As soon as you draw the ROI, the right-hand panel updates to show the emission spectrum of *only those pixels*. The Summary Dashboard at the bottom also updates to show the full XANES scan for that specific physical area.
3. **Spectral Channel ROI Selection (Spectrum to Map):**
   - Click and drag on the right-hand spectrum plot (or use the `ROI Start` / `ROI End` input boxes) to define an emission channel range (e.g. channels `21-35` or energy `1470-1500 eV`).
   - *Result:* The dashboard triggers a **GLOBAL REFRESH**, re-integrating the 4D stack across all energies for your selected channels and updating every spatial map.
   - To fit an element instead, run SDD calibration first, select its XRF emission line under **XRF Element Fit**, and click **Fit Gaussian ROI**. Emission lines are listed by increasing peak energy, with higher-energy lines retained at the end. The preview shows separate calibrated spectra and Gaussian fits for each available SDD, as well as their combined spectrum, using the currently displayed excitation energy and selected spatial area. Choose **ROI source** to use the combined fit (the default) or one detector's fit for the shared ROI, then click **Fit Gaussian ROI**. For example, choose the detector with the least scatter when fitting nitrogen. `ROI ±σ` sets the ROI half-width (default 2 standard deviations). The shared ROI updates all current detector maps; click `REFRESH PLOTS` to update the stack-average maps and summary. Refit after changing the displayed energy or spatial area; the preview is a snapshot.
   - Each preview shows its own fit, the reference emission energy, and the shared ROI from the selected source. A missing detector calibration, empty selection or failed selected-source Gaussian fit leaves the existing ROI unchanged and displays a warning. Other detectors' fits can fail without preventing a successful selected fit. A Gaussian may not separate overlapping emission and scatter peaks; applying an ROI derived from a cleaner detector to other detectors does not remove their scatter. Inspect the previews before interpreting the maps.
   - Stack filenames can provide an initial element selection, but automatic fitting at startup is **off by default**. Use `auto_element_roi=True` to infer and fit at startup, or supply `element="O-K"` to choose the line explicitly. Startup fitting can fall back if the Gaussian does not converge and reports that status.
4. **Global Contrast Slider:**
   - Located in the controls panel between the summary spectra and detector maps, the **"Image Contrast %"** range slider allows you to adjust the min/max percentiles for all map displays simultaneously (e.g. `[2.0, 98.0]`).
   - For scatter maps (`as_scatter_plot=True`), use **"Point Size"** to scale the square markers on all detector maps and saved PNG/TIFF images. `1.0` retains automatic sizing; smaller values shrink points and larger values enlarge them. Automatic zoom scaling remains active. Large points may overlap; this changes appearance only, not the data or ROI calculations. The control is disabled when no scatter maps are displayed.
5. **Synchronization:** Everything is synced! Drawing an ROI on `sdd1` will automatically apply the exact same ROI to `sdd2`, `sdd3`, and `sdd4`.
   - *Result:* High-resolution images are ready to be pasted directly into PowerPoint or other documents.

6. **Exporting Processed Data:**
   - In notebooks on Windows, macOS, and HPC, use the single coloured **Export** toolbar directly below the XANES summary figures, alongside **Switch to Polygon/Rectangle** and **Switch to Gray/Color**. For a single-energy map without XANES figures, this toolbar appears above the map controls. Duplicate buttons inside the summary figure are omitted. Outside notebooks, the figure retains its yellow buttons.
   - On a desktop, check for a file dialog or a raw/normalized choice if an export seems to be waiting. The dialogs are requested in front of other windows, but window-manager focus can vary; check the taskbar if needed. A cancelled dialog does not complete the export.
   - **Save XANES (CSV):** On HPC, edit the suggested filename in the panel below the toolbar and click **Save CSV**. If the name already exists, change it or explicitly choose **Overwrite CSV**; **Cancel** writes nothing. The full saved path or an error is displayed in the notebook. On desktop, the button opens the save dialog. Automatic `output_csv=True` exports retain their existing naming behavior.
   - **Save 3D XANES (PCA):** Also called "Save XANES Spectra for PCA/CA" (formerly "Save Normalized XANES Spectra for PCA/CA" / "Save PyMca Stack"). This exports a compact **3D HDF5 stack** where the spectrum is reduced to a single intensity value (from your detector ROI) per pixel and incident energy, for **PCA and Clustering**.
     - Choose **I0-normalized (default)** to export `I / I0`, using the selected internal/external I0 and its accepted modifications, or **Raw** to export `I` before I0 division. This choice does not change the dashboard's displayed normalization.
     - **Desktop dialog:** Yes = normalized, No = raw, Cancel = no export. **HPC notebook:** Click `Save 3D XANES (PCA)`, choose `Data` in the panel below the controls, then click `Save PCA/CA` or `Cancel`.
     - Both modes retain the same roll alignment, trimming, spatial ROI, detector channel/calibrated ROI, and active incident-energy calibration. Raw data is read from the original detector spectra, not reconstructed from a normalized stack. The existing IPFY flag is retained; PCA's standard scaling and IPFY processing are separate from I0 normalization.
     - Default filenames distinguish the inputs: normalized uses `*_PCA-CA.h5`; raw uses `*_Raw_PCA-CA.h5`. The file records `normalized=Yes/No` and `xanes_export_mode=normalized/raw`. Raw exports record `i0_source=None` and do not apply or annotate I0 modifications.
     - Normalized export requires usable I0 data; if unavailable, an error is reported instead of saving raw data as if it were normalized. Raw export does not require I0. On success, `saved_pymca_stack` is updated to the saved file, so the existing PCA/CA notebook cells use your chosen input.
     - For direct calls, use `save_pymca_stack_h5(path_pack, normalize=False)` for raw export; the default remains normalized. The command-line exporter also accepts `--raw`.
   - **Save 4D XRF (PyMca):** Also called "Save XRF Spectra for Elemental Analysis using PyMca" (formerly "Save 4D PyMca Stack"). This exports a **4D HDF5 hypercube** (`_Elemental_PyMca.h5`) containing the full raw spectrum for every pixel. Use this for **elemental peak fitting** in PyMca.
   - **Save XRF (CSV):** Exports the consolidated 1D fluorescence spectrum for the selected spatial area to a CSV file. **Column 1** is **`Energy_eV`** (Calibrated Energy in eV) for direct X-axis plotting in Excel/PyMca, **Column 2** is **`Channel`** (0-255), followed by individual detector counts (`sdd1`, `sdd2`, `sdd3`, `sdd4`) and **`Average_SDD`**. The header dynamically displays calibrated energy range `# SDD ROI Energy: min-max eV (ChStart-ChEnd)` when active.

7. **Sync Map ROI:**
   - The light green **"Sync Map ROI"** button is located directly above the energy maps on each individual detector's dashboard row. If you draw an ROI on one map and the summary spectrum doesn't automatically update, or if the visual regions get out of sync, click this button on the active map to force all other maps to align perfectly with your drawn ROI.

8. **Enable SDD Energy Calib:**
   - **How it Works:** Located in the dashboard settings area, checking the **"Enable SDD Energy Calib"** checkbox applies your saved calibration parameters (`gain` and `offset` stored in `sdd_calibration.json`) to all detectors in real-time.
   - **X-Axis and Units:** By default, the emission spectra X-axis, span selectors, and input boxes always display in **Energy (eV)**. When uncalibrated (box unchecked), a default approximate scale of `10 eV` per channel is used (mapping channel range `0-255` to `0-2550` eV). 
   - **Exact Calibration Mode:** Checking the box switches the scale from the approximate 10 eV/channel mapping to the **exact calibration parameters** calculated for each specific detector.
   - **ROI Inputs & Sync:** The **Spectral ROI Limits** input fields at the bottom are always labeled as `ROI Start (eV)` / `ROI End (eV)`. When exact calibration is enabled, selecting a region on any plot or typing an energy range defines physical energy boundaries. ROI selection perfectly synchronizes across all detectors by **Energy (eV)** rather than raw channels. This ensures that selecting an element's characteristic emission peak (e.g., Al-K at ~1486.7 eV) is accurate for all four SDDs, even if they have slight hardware offset differences.

**I0 Normalization, Smoothing & OD Division:**
- In the single-scan notebook plot, the same inline controls appear on Windows, macOS, and HPC. Choose the normalization source and click **Preview I0**:
  - **Internal I0 (`mcc1`):** Uses the Au mesh reference current collected during your scan.
  - **External I0 CSV:** Uses a previously collected standard (e.g., BN for Carbon C K-edge analysis).
- For an external reference, browse to a `.csv` or `.txt` file, click **Select File**, and confirm or change the Energy and Intensity columns before clicking **Preview I0**. The browser sees files accessible to the notebook kernel (local files for a local notebook, HPC files for an HPC notebook).
- The **I0 preview** lets you configure processing parameters:
  - **Smoothing:** Enable Savitzky-Golay smoothing with an adjustable window size to filter out noise in your $I_0$ standard.
  - **Energy Shift:** Apply an energy calibration offset (eV) to align the $I_0$ standard with your scan energies.
  - **Compound Optical Density (SF) Correction:** Optionally divide the $I_0$ signal by the Optical Density of a compound (e.g., BN) using the Henke database (`sf.py`), with custom density (g/cm³), thickness (µm), and auto-scaling. When **Divide by OD** is enabled, the OD curve appears below the original and modified I0 curves on the same energy axis.
  - **CSV compatibility:** OD correction descriptions use plain-text `density` and `thickness` labels with `g/cm^3` and `um` units, avoiding a Windows decoding error in readers such as Axis2000. CSVs remain UTF-8 with a BOM. For previously exported files that fail to open after BN correction, restart the kernel, rerun the analysis with the updated code, and save the XANES CSV again.
- The preview shows the original I0 alone until a modification is selected; then it overlays the modified curve. Use an odd smoothing window of at least 3 points and no longer than the spectrum. Click **Apply** to build the dashboard using the previewed I0, or **Cancel** in the preview to build it using the original I0. **Cancel plotting** on the source panel stops without building the dashboard. Invalid settings disable Apply and show an error.
- If an MCC or SDD file has fewer rows than scan coordinates, the dashboard warns and uses the available rows in file order; absent entries are excluded from means rather than treated as zero. The file may not identify where a row was lost, so positions and ROI-based results for incomplete scans cannot be verified without checking the acquisition. SDD sums may also be lower when fewer points were recorded. Missing or zero I0 values produce gaps (`NaN` in CSV), not a substitute divisor.
- **Normalized Plot Titles:** $I_0$ normalization details are formatted into compact, 2-line small print (`fontsize=8.5`) above normalized subplots so long parameter strings never overlap or crowd the spectral curves.

**IPFY Mode (Inverse Partial Fluorescence Yield):**
- **Purpose & Inversion Math:** When **"IPFY Mode (Invert for PCA)"** is checked, the normalized spectra $N(E) = \text{RAW}(E) / I_0(E)$ are inverted by multiplying by $-1$ and shifted by a baseline constant:
  $$\text{Offset} = |\min(-N(E))| + 500 = \max(N(E)) + 500$$
  $$\text{IPFY}(E) = -N(E) + \text{Offset}$$
  This transforms inverse fluorescence dips into positive absorption-like XANES peaks with a 500-unit baseline offset above zero, making them directly ready for PCA, K-Means clustering, and speciation.
- **CSV Export & TEY Behavior:** Clicking **"Save XANES Spectra"** while IPFY Mode is active exports the inverted and baseline-shifted IPFY normalized fluorescence spectra into `NORM_IPFY_sdd1` through `NORM_IPFY_Average_SDD`. Total Electron Yield (TEY / `mcc4`) is already a direct upright absorption spectrum, so it is preserved as standard $I_0$-normalized ($\text{TEY} / I_0$) without inversion to overlay accurately with the IPFY spectra.
- **Header Metadata Transparency:** The saved CSV header includes complete IPFY mathematical details:
  - `# IPFY Mode: Active`
  - `# IPFY Math Operation: Normalized_IPFY_SDD = (-1 * (RAW / I0)) + Offset`
  - `# IPFY Baseline Formula: Offset = abs(min(-1 * (RAW / I0))) + 500`
  - `# IPFY Detector Offsets: sdd1: +<offset1>, sdd2: +<offset2>, sdd3: +<offset3>, sdd4: +<offset4>`

**Exporting Data & Research Metadata Caching:**
- When saving spectra or data from the summary dashboard, you can toggle **"Add Sample Specific Information to File Header"** or click the green **"Edit Metadata"** button located directly on the control panel.
- **Unchecked (Default):** Skips the metadata prompt and includes a standard header containing all relevant beamline parameters (`Endstation:`, `# Grid Dimensions: Nx x Ny (# points)`, `# Time Per Image:`, and `# SDD Calibration: Active (Scan: ..., Edges: ...)`).
- **Checked / Edit Metadata:** Opens an expanded dialog where you can add or edit sample-specific research metadata (Compound Name, Chemical Formula, Authors, Affiliation, Element, Edge, Preparation Method, Calibrated To, Calibration Reference, Temperature, Scan Mode, Chamber Conditions, Spot Size, Comments). This information is expected to be used primarily for **reference compounds** submitted to the [Canadian Light Source X-ray Absorption database](https://xasdb.lightsource.ca/) and the [Federated Research Data Repository (FRDR)](https://www.frdr-dfdr.ca/repo/).
- **Persistent Memory & Auto-Filling Across Scans:** All research metadata entries are automatically cached in Python memory and atomically saved to disk (`~/.sgm_last_metadata.json`). When loading a new scan, opening the dialog pre-fills all your previous research parameters while automatically substituting **Sample Name** (`Name`) with the current scan's name, allowing single-click confirmation or quick on-the-fly editing without re-typing.
- **Re-Editing Anytime:** You can click **Edit Metadata** or save again at any time to review or modify the pre-filled metadata fields before or after exporting.

- **Live Spatial Deconvolution:**
  - **Purpose:** Restores spatial resolution lost to the finite size of the X-ray beam spot (PSF) and scanning motion blur.
  - **How to Use:** Located in the dashboard controls panel under the label **Deconvolution (Live)**. Check **"Enable Deconv"**, select the algorithm (**Richardson-Lucy** or **Wiener Filter**), and adjust the **PSF FWHM (µm)** slider to match your estimated beam size (e.g. $10\,\mu\text{m}$).
  - **Iterative Optimization:** For Richardson-Lucy, use the **Iterations** slider to tune the deblurring intensity (typically 15 to 30 is optimal).
  - **Responsiveness:** Sliders use delayed updates (`continuous_update=False`) to avoid CPU lag during dragging. The calculation runs immediately once you release the slider handle.
  - **Stability Notes:** Utilizes a custom division-by-zero epsilon check ($10^{-12}$) and intensity normalization to prevent NaNs and solid-color blank plots on masked/trimmed margins.

**Map Rendering Mode: `as_scatter_plot=False` vs. `as_scatter_plot=True`**

When calling `plot_sgm_bsky_data(sgm_data, as_scatter_plot=...)`, you can choose between two spatial map rendering modes:

| Feature | `as_scatter_plot=False` (Default — `tripcolor`) | `as_scatter_plot=True` (Pixel-Matched `scatter`) |
| :--- | :--- | :--- |
| **How It Works** | Builds a **Delaunay triangulation** (`ax.tripcolor`) connecting exact $(x, y)$ stage coordinates into a continuous, gap-free polygonal mesh (`shading='flat'`), automatically masking stretched triangles across missing quadrants or L-shaped gaps. | Plots each $(x, y)$ measurement as an individual **square marker** (`marker='s'`, `linewidths=0`) whose area ($s$ in $\text{pt}^2$) is dynamically sized to match the physical grid spacing on screen. |
| **Advantages** | - **True edge-to-edge geometry:** Adjacent points meet at exact shared polygon boundaries with **zero overplotting**, regardless of zoom level or figure DPI.<br>- **Zero directional/serpentine bias:** Completely immune to marker draw-order effects on bidirectional (snake) fly-scans.<br>- **Smooth zoom & vector export:** Polygons scale naturally in physical $(x, y)$ data coordinates. | - **Discrete raw point inspection:** Shows each raw measurement point independently without triangulating between neighbors.<br>- **Fast point-cloud rendering:** Useful for sparse, irregularly sampled, or non-gridded coordinate sets where triangulation is undesirable.<br>- **Crisp L-shaped / staggered outer edges:** Never attempts to bridge concave boundary corners with triangles. |
| **Disadvantages** | - **Slightly slower initial mesh build** on very large stitched point clouds ($>250\text{k}$ points).<br>- Requires edge-length masking (`max_edge`) so triangles do not stretch across wide empty gaps between non-contiguous tiles. | - **Draw-order overlap sensitivity if markers exceed 1 pixel:** Because SGM fly-scans run bidirectionally (even rows left $\rightarrow$ right, odd rows right $\rightarrow$ left), oversized markers cause dark background points to overwrite opposite sides of thin bright features on alternating rows.<br>- *(Note: `plot_sgm_bsky_data` now attaches a dynamic pixel-matched resizer `compute_optimal_scatter_size` / `attach_dynamic_scatter_resizer` that automatically scales $s$ to ~1 physical pixel step, eliminating shifted-shadow artifacts while zooming or exporting).* |
| **When to Use** | **Recommended for most maps**, especially high-resolution fly-scans ($200 \times 200$ to $500 \times 500+$), samples with fine/thin high-contrast features (e.g., thin ridges, cell walls, punctate particles), and publication figures. | Useful when inspecting **low-resolution/coarse maps**, verifying **raw discrete sampling locations** (e.g., checking for dropped points or irregular step spacing), or viewing **staggered multi-tile layouts** as discrete point clouds. |

  - **Why Bidirectional (Serpentine) Fly-Scans Can Show a "Shifted Shadow" with Fixed Scatter Markers (and Why It Appeared on Stitched High-Res Maps):**
    - **Did the beamline scanning method change? No.** Both older scans (e.g., July 2026 Butterfly Wing maps) and newer scans (e.g., October 2026 Wheat maps) use the exact same **bidirectional (serpentine / snake) hexapod fly-scan** (even rows scan Left $\rightarrow$ Right, odd rows scan Right $\rightarrow$ Left).
    - **How serpentine order interacts with oversized markers:** Matplotlib renders scatter points sequentially in array order. When Matplotlib's fixed default marker size (`s = 36` $\text{pt}^2$, a $6\text{ pt} \times 6\text{ pt}$ square) was larger than a single pixel step, dark background points immediately following a narrow bright feature overwrote the **right half** of the square on even rows (`L → R`) and the **left half** on odd rows (`R → L`), visibly splitting thin ridges or dots into two shifted copies.
    - **Why it wasn't noticeable before:**
      1. **Default is `as_scatter_plot=False` (`tripcolor`):** `interactive_roll_align`, `interactive_stitching_trim`, and the default `plot_sgm_bsky_data(..., as_scatter_plot=False)` all use `tripcolor` (no overlapping markers). Only notebooks explicitly passing `as_scatter_plot=True` used `scatter`.
      2. **Sample Morphology:** Samples with **very thin, high-contrast ridges or punctate spots (~2–4 pixels wide) against a dark background** (like the wheat Si K-edge ridge) get split in half by trailing dark pixels, whereas broader continuous regions (like butterfly wing veins/scales or $30 \times 30$ to $60 \times 60$ XANES stacks) blend interior overlaps smoothly.
      3. **Wide Staggered Multi-Tile Span & Compact 30%-Smaller Subplots:** Fitting a wide staggered 3-tile span (~900 pixels across $5.8\text{ mm}$) into the compact $\sim 157\text{ pt}$ subplot shrunk each pixel to $\sim 0.17\text{ pt}$, making a $6\text{ pt}$ marker span $>30$ pixels until dynamic pixel-matched sizing (`compute_optimal_scatter_size`) was introduced.
    - *(See [`SGM_Map_Rendering_and_Scatter_Plot_Guide.md`](SGM_Map_Rendering_and_Scatter_Plot_Guide.md) for the complete standalone reference).*

### 3.1 `plot_sgm_bsky_data_batch.py` (Batch Processing & Comparison of Multiple Scans)
**Purpose:** Enables batch processing and side-by-side comparison of XANES spectra across multiple loaded stack scans (`SGM_BSky_Data_Analysis-batch.ipynb`). It processes all scans using unified spatial and spectral ROI parameters, normalizes the spectra ($I_0$ internal/external with optional smoothing, energy shift, and optical density correction), and exports a summary CSV for each scan. On HPC, raw scan paths are redirected to their matching preprocessed directories.

**Optional multiple-edge batches:** In the batch notebook, `MULTI_EDGE = False` preserves the usual single-batch workflow. Set it to `True` and run the cell to open the multi-edge setup; no paths or filename patterns need to be typed.

For example, one user can have `C-K` scans configured with internal MCC1 and `O-K` scans configured with a browsed external I0 file. Each edge has its own settings, shared by the scans assigned to that edge; different edges do not share their I0 or ROI configuration.

1. Browse to the folder containing the user's scans and click **Add Current Folder**. HDF5 files in that folder and its subfolders are listed. Edge names are only suggestions based on explicit tags such as `_c_k_` in the scan folder or filename; review every assignment. Select one or more scans, enter an edge name such as `C-K`, and click **Assign selected** to correct them. Use **Exclude selected** for survey maps or unrelated files. Every `UNASSIGNED` file must be assigned or explicitly excluded.
2. Click **Configure edges**, expand each edge, and choose its own internal MCC1 or external I0. For external I0, browse to a CSV/TXT file, select it, and check its energy and intensity columns. Each edge has independent I0 smoothing, constant, external I0 shift and optical-density options, plus calibration, ROI, incident-energy shift, map area, and plot options. Uncheck **Enable edge** to skip an edge.
3. Click **Review settings** and check the listed scans, exclusions, I0 sources, and options. Changing an assignment or setting invalidates the reviewed snapshot; configure or review again as prompted. When new scans arrive, select the folder again and review the updated list.
4. Run the plotting cell and click **Confirm and process edges**. Each enabled edge gets its own batch dashboard, ROI controls, raw and normalized plots, and **Save XANES Spectra CSVs** button. Save each edge separately; no report is generated. On HPC, CSV destinations follow the existing raw-to-preprocessed mapping and the CSV header records the edge and I0. The browser settings are held in the current notebook session; processing and CSV saving are not automatically scheduled.

External I0 must cover every shifted scan energy; there is no extrapolation or fallback to internal I0. Smoothing requires an odd window of at least 3 points. The scan energy shift and external I0 shift are separate settings. Automatic and emission-energy ROIs require saved SDD calibration for every detector. Automatic fitting uses the first stack in that edge and the specified element's default emission line; choose an explicit emission-energy ROI if that line is not appropriate. A failed fit stops that edge rather than silently using a default ROI. Invalid I0 or missing calibration is reported instead of silently substituted.

**Incomplete scans:** Multi-edge mode warns and displays a gap for the entire affected detector and energy when its SDD file is missing or incomplete. This is conservative: the available rows are not mapped to guessed positions. Shortened or missing MCC files likewise produce gaps for MCC1 and MCC4 at that energy. With internal I0, an MCC1 gap also leaves normalized values at that energy as gaps; an external I0 can still normalize complete detector data. Smoothing an internal I0 with gaps can extend gaps to neighboring energies. CSVs use `nan` for gaps, and detector averages use only available detectors, so the contributing detectors can change between energies. Automatic ROI fitting excludes incomplete spectra; if it cannot fit, choose another ROI. Inspect the warnings and acquisition data when interpreting results.

**Batch Workflow & Features:**
- **Incident-energy shift:** `energy_shift=10` moves every XANES spectrum by +10 eV while retaining its measured intensities. CSV exports include both shifted and original incident energies. This is separate from the SDD emission-energy calibration and the external I0 preview's own energy shift.
- **HPC batch selection:** Run the `sgm_data_batch = analyze_sgm_bsky_data_batch()` cell and navigate to the project in the in-notebook browser. Add individual `.h5` files from one or more folders with **Add Selected File**, or use **Add Current Folder** to include `.h5` files recursively from the current folder and its subfolders. Duplicate files are added only once. Remove selected entries or clear the selection as needed, then click **Load Batch**. Wait for the loaded-scan summary before running the batch plotting cell. The returned list is initially empty and is populated when loading finishes; Cancel before loading leaves it empty. Desktop selection and explicit file-path lists continue to work as before.
- **Scan and spectrum identification:** The batch loading summary shows **Sample Name** and a single **Scan Name**, without a duplicate filename entry. Each raw/normalized figure has one shared **Sample Name** legend to the right, outside the spectra; entries omit scan timestamps, `stack_data`, and waterfall offset suffixes. Colors are consistent across detector and MCC subplots. Waterfall mode still adds display-only vertical offsets to separate curves; these are not measured intensities. Raw and normalized plot titles display the selected **SDD Energy ROI in eV**, including after manual refresh. Without SDD calibration, channel units are retained and explicitly marked as energy unavailable.
 - **Automatic element ROI:** Use `plot_sgm_bsky_data_batch(sgm_data_batch, auto_element_roi=True)` and choose to apply SDD calibration. The first multi-energy spectrum stack (skipping survey maps) is fitted using the same element-detection and Gaussian-fitting helper as the single-scan dashboard; its energy window is applied to every scan with detector-specific calibration. Optional `element="Si"` overrides element detection and `n_sigma=2.0` controls the fit width. A successful fit overrides `xrf_roi`; if fitting or calibration is unavailable, an explicit warning is printed and the supplied ROI (or default channel ROI) is retained. The ROI inspector remains available for manual changes.
1. **Interactive XRF ROI Inspector (Tab 0):** The batch dashboard includes an integrated XRF spectrum inspector. You can click and drag the mouse on the peak (or use the interactive span selector) to dynamically adjust your spectral ROI (`xrf_roi` in eV or `channel_roi`), or type exact bounds into the `ROI Start` and `ROI End` input fields.
2. **Live Batch Refresh:** Click the green **REFRESH BATCH PLOTS** button to instantly re-calculate and update all raw and normalized XANES spectra across every loaded scan.
3. **$I_0$ Selection & Interactive Preview:** Windows, macOS, and HPC notebooks use the same inline controls. Choose **Internal Au Mesh I0** (`mcc1`) or **External I0 CSV**, then click **Continue**. For internal I0, select a scan to preview; the same processing settings are applied separately to each scan's own I0. For external I0, browse to a CSV or TXT file, click **Select File**, confirm or change the **Energy** and **Intensity** columns, then click **Preview I0**. **Apply** uses the modifications; **Cancel** in the preview uses the original I0. The batch plots appear after this choice. Processing options include:
   - Apply **Savitzky-Golay smoothing** with an adjustable window size.
   - Apply an **Energy Shift (eV)** to align the $I_0$ standard with your scan energies.
   - Divide by **Compound Optical Density (OD)** using the Henke database (`sf.py`), with configurable chemical formula, density (g/cm³), thickness (µm), and auto-scaling. The OD curve appears below the original and modified I0 curves on the same energy axis.
4. **SDD Energy Calibration:** The notebook setup shows saved calibration details and a representative SDD spectrum from a loaded sample in channels alongside its calibrated energy spectrum. The selector identifies the sample, scan, and detector; the incident energy is shown below the plots. Choose a spectrum to inspect, then check or uncheck **Apply SDD calibration**. Applying it requires valid saved parameters for every detector in the batch; otherwise a warning is shown and the batch can continue without calibration. When active, it uses energy-equivalent physical bounds (eV) to ensure cross-detector alignment.
5. **Waterfall Offset Option:** Offers an optional vertical offset to separate and stagger spectral lines for clear comparison.
6. **Comparative Figures:** Generates multi-panel comparative figures for both **RAW** and **NORMALIZED** XANES spectra across all scans. The notebook uses the compact XRF, raw, and normalized figure layout. Normalized titles use compact multi-line formatting so long $I_0$ parameters never overlap the plots.
7. **CSV Export:** Click the yellow **Save XANES Spectra CSVs** button to export individual XANES summary CSV files (`<ScanName>_Rect_<ROI>_summary.csv`) with complete metadata headers. In notebooks, a scan under `<project>/raw/<date>/<scan>/` is saved in its matching `<project>/preprocessed/<date>/<scan>/` directory, created if needed. Other paths without a `raw` component retain their existing destination. The full path of each saved file or any error appears below the button; if a file already exists, the new file gets a numbered suffix. Non-notebook calls retain their existing destination and overwrite prompt.

### 3.2 `plot_2d_rixs_map.py` (2D Incident vs. Emission RIXS Maps)
**Purpose:** Generates 2D heatmaps of Incident Energy (X-axis) vs. Emission Energy/Channel (Y-axis) for RIXS and 2D XRF map visualization.
- **Orientation:** Incident energy is plotted on the X-axis (eV) and Emission energy (eV) or channels (0-255) on the Y-axis.
- **Grid Layout:** Plots are displayed compactly side-by-side (1x2 for 2 detectors, 2x2 grid for 4 detectors).
- **Interactive Save Button:** Includes a yellow **"Save 2D Map"** button on the figure canvas so you can inspect the image on screen first before choosing to save to the original data folder with overwrite confirmation.

### 3.3 `plot_selected_emission_spectra.py` (Overlaid Emission / XRD Spectra & Peak Dispersion Analysis)
**Purpose:** Extracts and overlays 1D emission/XRD spectra for selected incident energies and derives quantitative peak shifts as a function of incident energy.
- **Detector Selection (`detector`):** Accepts individual detectors (`'sdd1'`, `'sdd2'`, `'sdd3'`, `'sdd4'`), `'average'` (averaging all detectors), or **`'all'`** to automatically plot every detector present in the stack.
- **Dual-Panel Display (`plot_mode='both'`):**
  - Rendered in a compact, viewport-friendly figure size (30% smaller, $10.0 \times 4.2$ inches) so both panels are fully visible simultaneously on any screen without horizontal scrolling.
  - **Left Panel (Spectra Overlay):** Overlays 1D emission spectra with individual curve colors, optional waterfall vertical offsets (`apply_waterfall=True`), and marks fitted peak positions directly on each spectrum.
  - **Right Panel (Peak Dispersion Curve):** Plots detected Emission Peak Position ($E_{\text{emission}}$ in eV) vs. Incident Energy ($E_{\text{inc}}$ in eV).
- **Peak Tracking Capabilities (`track_peak='both'`, `'scatter'`, or `'fluorescence'`):**
  - **Elastic Scatter Peak ($E_{\text{emission}} \approx E_{\text{inc}}$):** Follows the diagonal reference line with an expected slope of $1.000$, validating detector energy calibration and linearity.
  - **Characteristic Fluorescence Peak ($E_{\text{emission}} \approx E_{\text{fluor}}$):** Follows a horizontal reference line (e.g. Mg K-edge at $1253.6\text{ eV}$), revealing subtle resonant Raman shifts or verifying peak stability.
- **Deconvolution:** Employs a joint double-Gaussian model when the scatter peak and fluorescence peak overlap near the absorption threshold ($<160\text{ eV}$ separation) to completely prevent peak pulling or cross-talk.
- **Automatic Element Lookup:** Automatically detects the target element and edge from scan/sample names (e.g. `TyMg807` -> Mg K-edge at $1253.6\text{ eV}$) or energy range proximity, or accepts explicit `element='Mg'` and `edge='K'`.
- **Interactive Save Buttons:**
  - **"Save Plot":** Exports the dual-panel figure (PNG/PDF/SVG).
  - **"Save Spectra & Shifts (CSV)":** Exports a comprehensive CSV file containing a **Peak Dispersion Summary Table** (`Incident_Energy_eV`, `Scatter_Peak_eV`, `Scatter_FWHM_eV`, `Scatter_Amp`, `Fluor_Peak_eV`, `Fluor_FWHM_eV`, `Fluor_Amp`) followed by the full 256-channel spectra.

### 4. `pca_xanes_analysis.py`
**Purpose:** Performs Principal Component Analysis (PCA) to reduce the dimensionality of the XANES stack and isolate the primary chemical variations (components) while filtering out background noise.
**How it works:**
- Flattens the 3D stack, scales the data, and computes eigenvectors (Loadings) and eigenimages (Scores).
- Automatically filters out dead/empty pixels to prevent math errors.
- Saves eigenvectors to a CSV and the eigenimages back into the HDF5 file under `entry/pca_results`.
- Displays spatial map axes with physical units **`X (mm)`** and **`Y (mm)`**.

> [!IMPORTANT]
> **Data Normalization & Scaling in PCA/CA:**
> - **$I_0$ Intensity Normalization:** Choose the input during PCA/CA export: the default `_PCA-CA.h5` contains data normalized by $I_0$ (via `mcc1 (Au Mesh)` or external standards), while `_Raw_PCA-CA.h5` contains intensities before I0 division. PCA and clustering use the chosen saved stack; they do not apply another I0 division or recover raw values from normalized data.
> - **Metadata & Header Transparency:** PCA execution logs, plot suptitles, and saved vector CSVs (`*_pca_vectors_<dataset>.csv`) include explicit normalization info:
>   `# Normalized: Yes (I0 Source: Internal (mcc1 / Au Mesh))`
> - **Standard Scaling (Z-score Normalization):** Before performing the PCA decomposition, the data is automatically centered (mean subtracted) and scaled (divided by standard deviation) using `scikit-learn`'s `StandardScaler` to prevent high-intensity features/energies from disproportionately dominating the variance.
> - **Automatic HDF5 File Redirection:** If an `_Elemental_PyMca.h5` 4D hypercube file path is selected by mistake, `resolve_pca_h5_path` automatically detects it and redirects to the corresponding 3D XANES stack (`_PCA-CA.h5`).

**Multi-Detector "Run All" Mode:**
- You can process individual datasets (like `average`) or you can tell the script to run **all** datasets at once (`sdd1`, `sdd2`, `sdd3`, `sdd4`, and `average`).
- Running them all at once automatically generates comparative, side-by-side grids (one for eigenimages, one for eigenvectors) so you can easily spot detector-specific artifacts or verify consistency across all SDDs. All figure titles display $I_0$ normalization metadata (e.g. `[Normalized: Yes (I0 Source: Internal (mcc1 / Au Mesh))]`).
- *Note: To maintain high visibility in Jupyter, these large comparative grids are rendered with a built-in horizontal scrollbar, preventing them from overflowing or shrinking too small.*

**Separate, numbered analysis runs:**
- `run_pca_all_detectors` creates `PCA Analysis/Run_001` within the scan folder (the folder containing the input stack HDF5). Further runs create `Run_002`, `Run_003`, etc., without reusing an existing run folder.
- `run_clustering_all_detectors` similarly creates `Cluster Analysis/Run_001`, `Run_002`, etc. When its input is a saved PCA run, the cluster folder is still created under the original scan folder, not nested inside the PCA run.
- Each run contains **all of its exported images and CSVs plus an independent HDF5 copy**, with the original filename. Analysis is performed on that copy: the input HDF5 and previous runs are not modified. The HDF5 copy records the source path, creation time (UTC), and requested component/cluster count.
- Both functions return the **new run's HDF5 path**. Keep assigning those return values so clustering and the merger use the intended saved analysis:
  ```python
  pca_results = run_pca_all_detectors(h5_path, n_components=3)
  cluster_results = run_clustering_all_detectors(pca_results, n_clusters=7)
  interactive_cluster_merger(cluster_results)
  ```
- To reopen an older run, pass its saved HDF5 path to the merger or use it as input to a new analysis. A new analysis always gets a new run folder. Full output paths are printed in the notebook.
- Independent HDF5 copies require additional disk space, approximately one input-file copy per run plus the analysis results. Existing exports are not moved. Direct single-detector calls (`pca_xanes_analysis` and `cluster_xanes_analysis`) retain their existing in-place saving behavior; automatic run isolation applies to the two **run-all** functions.
- Restart the notebook kernel after updating, then rerun the setup/import cells before creating new runs.

### 5. `cluster_xanes_analysis.py`
**Purpose:** Uses K-Means clustering on the PCA scores (eigenimages) to group pixels that share similar XANES signatures.
**How it works:**
- You specify the number of clusters ($k$).
- The algorithm assigns each valid pixel to a cluster, producing a spatial map of distinct "zones" or species.
- It then computes the average XANES spectrum for all pixels within each cluster.
- Plot legends show the number of pixels in each cluster. Waterfall offsets are display-only and do not change the spectra or pixel counts; in the multi-detector comparison, the legend above the spectra belongs to the rightmost detector.
- The multi-detector summary displays maps above spectra in one figure with a shared title. It saves a combined `_cluster_comparison.png` as well as separate map and spectra PNGs.
- Saves the cluster maps and extracted spectra to CSVs, PNG previews, and back into the HDF5 file.
- All exported CSV headers (`*_cluster_spectra_summary.csv` and `*_all_detectors_cluster_sums.csv`) and figure suptitles document $I_0$ normalization details (e.g., `# Normalized: Yes (I0 Source: Internal (mcc1 / Au Mesh))`).
- Automatically redirects `_Elemental_PyMca.h5` inputs to `_PCA-CA.h5`.

**Multi-Detector "Run All" Mode:**
- Just like the PCA analysis, you can cluster all SDD detectors and the `average` simultaneously.
- All exports and the independent analysis HDF5 are grouped in a fresh `Cluster Analysis/Run_NNN` folder for each call; see **Separate, numbered analysis runs** above.
- This outputs a comparative grid of cluster maps and a grid of the extracted cluster XANES spectra. It is extremely useful for validating that the chemical zones detected are real sample features and not just anomalies occurring on a single detector.
- *Note: Similar to PCA, these multi-detector outputs are rendered as horizontally scrollable figures within Jupyter Notebooks.*
- **Summary display:** The maps and spectra share one title; scroll horizontally to see all detectors. The legend above the plots gives the pixel counts for the rightmost detector, not all detectors. With `apply_waterfall=True`, a zero or unspecified `waterfall_offset` selects automatic spacing.
- **If the summary shows only a figure title:** Restart the kernel and rerun the setup/import cells to load the updated display code. Restore the PCA input by rerunning the required earlier cells or using a saved PCA run's HDF5 path, then rerun clustering. The run's printed output also gives the path to `_cluster_comparison.png`, which contains the combined summary, and to separate map and spectra PNGs.
- **Mean versus Sum in `*_cluster_spectra_summary.csv`:** Both combine the spectra from all pixels belonging to a cluster, separately at each energy (not by summing across energies).
  - **Mean:** The sum of pixel intensities divided by the number of cluster pixels, representing the average spectrum per pixel.
  - **Sum:** The total signal from all pixels in the cluster, without division. It reflects both cluster size and signal strength.
  - For the original spectra, **Sum = Mean x number of cluster pixels**. For example, a cluster with 100 pixels and a mean intensity of 10 at one energy has a summed intensity of 1,000 at that energy. Mean and Sum have the same spectral shape, differing only by this scale factor.
  - **Which to use:** Mean is generally preferable for comparing XANES spectra between clusters of different sizes. Sum describes the cluster's total signal; a larger sum alone does not establish a higher concentration.
  - **IPFY mode:** This relationship applies to `Mean_Original` and `Sum`, not to the separately transformed, peaks-up `Mean_PFY` spectrum.
- **Data-preserving cluster map images:** Each detector also saves `<scan>_<detector>_cluster_map.png` and `.tiff` beside the run's HDF5 copy, even with `show_individual_plots=False`. These are map-only images at the original pixel dimensions, without axes, borders, resizing, or interpolation. Pixel value **0** means masked/invalid; values **1, 2, ...** identify the same numbered clusters as the plot and spectra CSVs. The HDF5 map remains unchanged (zero-based clusters and `-1` for invalid pixels).
  - The **TIFF** stores lossless unsigned 16-bit cluster labels and is recommended for quantitative image analysis. The **PNG** preserves label indices with plot-matching colors and a transparent invalid-pixel background for up to 255 clusters; larger cluster counts use a 16-bit grayscale PNG. Some image readers expand a color PNG into RGB; use the TIFF when you need the numeric labels directly.
  - Both files embed metadata describing the label numbering and original X/Y coordinates in mm, in row/column order. Full save paths appear in the notebook output. Existing PNG figure previews containing the map and spectra, and the comparison figures, are retained.
- **Double-click to copy (Windows):** Double-click a live clustering figure to copy the **whole figure**, including titles, axes, legends, maps, and spectra, for pasting into PowerPoint or Word. In Jupyter, run `%matplotlib widget` before plotting; the scrollable outputs retain their live canvases. Static/inline outputs cannot receive double-clicks and show guidance to switch backends. Copying uses the Python host's Windows clipboard; a remote HPC kernel cannot write to your local clipboard.
- **Separate detector spectra CSVs:** `run_clustering_all_detectors` automatically saves `<scan>_sdd1_cluster_spectra.csv` through `<scan>_sdd4_cluster_spectra.csv`, plus separate files for `average` and `selected_average` when available. They are saved beside the run's HDF5 copy, and the full paths are printed in the notebook output.
  - Each file contains energy (eV) followed by one cluster-averaged spectrum per column. The commented column descriptions identify `Cluster_1`, `Cluster_2`, etc., matching that detector's plot labels (`C1`, `C2`, etc.). Cluster numbers are assigned independently for each detector.
  - Values match the plotted spectra before display-only waterfall offsets or energy-axis zooming. In IPFY mode, these files contain the peaks-up PFY spectra shown in the plot; the existing `*_cluster_spectra_summary.csv` retains the original means, PFY means, and sums.
  - Existing summary and combined-sums CSV exports are unchanged. Restart the notebook kernel after updating the code, then rerun the clustering cell to generate the new files.

**Metadata & CSV Export:**
- All clustering CSV exports include a standard header with beamline metadata and $I_0$ normalization details (`# Normalized: Yes (I0 Source: Internal (mcc1 / Au Mesh))`).
- **Pass `metadata` dict:** To ensure headers are complete (Project, Date, etc.), pass the `pp` (path_pack) dictionary from `analyze_sgm_bsky_data` to the `metadata` parameter of the clustering functions.
- **Full Metadata Mode:** You can enable `use_full_metadata=True` to prompt for detailed research metadata (Authors, Affiliation, etc.) before saving.

### 6. `interactive_cluster_merger.py`
**Purpose:** A powerful interactive dashboard that lets you review the K-Means clustering results, combine similar clusters, and extract a single, high signal-to-noise XANES spectrum.
**User Interaction (GUI):**
- The cluster map and solid spectral lines use the same per-detector colors as the clustering results.
- Cluster numbers identify the color-coded groups of pixels in each detector's clustering result; they are labels, not intensity values. Cluster numbers are assigned independently for each detector.
- Merger plots scroll horizontally in narrow notebook windows.
- The dashboard displays the cluster map alongside two spectral views: actual intensity with the pixel-weighted merged average, and vertically offset cluster spectra. The waterfall spacing is automatic and does not change the saved merged spectrum.
- For IPFY data, actual intensity shows the original IPFY values; the offset view uses the shifted, inverted PFY curves shown by clustering.
- The spectrum Y-axes scale to the displayed curves, with legends to the right.
- **Detector Dropdown:** Switch between available results such as `sdd1`, `sdd2`, `sdd3`, `sdd4`, `average`, or `selected_average` to see how clustering performed across different detectors.
- **Checkboxes:** Check or uncheck clusters ($C1, C2, C3...$) to see their combined average spectrum update in real-time. The map will also mask out unselected clusters so you can verify exactly which spatial regions are contributing to your spectrum.
- **Normalization Info:** Displays $I_0$ normalization source details (e.g. `Data Normalized: Yes (I0 Source: Internal (mcc1 / Au Mesh))`) in the UI header and saved CSV headers.
- **Save Button:** Click "Save Merged Spectrum" to export the live spectrum to a CSV file (includes beamline metadata and normalization info in the file header). For numbered PCA or clustering runs, saving defaults to the scan folder containing the input stack, outside the run folders. For other HDF5 files, it defaults to that file's folder. On desktop, you can choose a different destination in the save dialog; cancelling saves nothing. Without a GUI, an existing filename receives a numbered suffix. The full saved path or an error appears below the plots. Saving a merged spectrum does not create another cluster run.
- **Auto-Redirection:** Automatically resolves `_Elemental_PyMca.h5` paths to `_PCA-CA.h5`.

### 7. `save_pymca_4d_stack_h5.py`
**Purpose:** Packages the final normalized and aligned data into a multi-mode HDF5 file specifically formatted for PyMca.
**How it works:**
- It creates three distinct datasets: `sdd_xrf_stack_3d`, `sdd_xanes_stack_3d`, and a `full_4d_measurement`.
- It injects strict **Nexus (`NXdata`) metadata** (`x_indices`, `y_indices`, `channels_indices`) so that PyMca automatically understands the difference between spatial axes (the map) and spectral axes (the energy/channels).

### 8. `sum_mcc1_spectra.py`
**Purpose:** Extracts and aggregates the internal `mcc1` current across multiple HDF5 scans. Used when internal normalization is preferred over external standards.
**User Interaction (GUI):**
- When run, a window titled **"MCC1 Spectra Summator"** will appear.
- Click **"Load Stack HDF5 Files"** to select one or multiple `.h5` stack files.
- On the left panel, you will see checkboxes for every loaded file, along with **"Select All"** and **"Deselect All"** buttons for quick management. Unchecking a file will immediately remove it from the **Selected Average**.
- The right panel displays the plot, showing individual active spectra (faded). It overlays two summary lines:
  - **Global Average (All Files):** A black dashed line showing the average of all loaded files, regardless of checkbox state.
  - **Selected Average:** A thick red solid line showing the average of only the checked files.
- Click **"Save Average to CSV"** to export the *Selected Average* data, which can then be used in the normalization steps.
- Click **"Close Dashboard"** (or the window 'X') to cleanly exit the application loop.

---

## Exporting & External Analysis

### Exporting the Notebook to HTML and PDF
If you need to share your analysis, save your progress, or print the notebook to a PDF for record-keeping, the most reliable method is to export it to HTML first.

**Method A: Using the Terminal (Recommended for PyCharm/VSCode users)**
Since IDEs often hide or remove the classic Jupyter export menus, the command line is the easiest way:
1. Open the Terminal in your project (e.g., the "Terminal" tab at the bottom of PyCharm).
2. Run the following command:
   ```bash
   .venv\Scripts\python -m nbconvert --to html SGM_BSky_Data_Analysis.ipynb
   ```
3. A file named `SGM_BSky_Data_Analysis.html` will be generated in your project folder.

**Method B: Using the Jupyter Web Interface**
If you are running Jupyter in a web browser:
1. Navigate to the top menu bar.
2. Click **File > Save and Export Notebook As...** (or "Download as").
3. Select **HTML** from the dropdown menu to download the file.

**Converting to PDF:** 
Once you have the HTML file, open it in any modern web browser (Edge, Chrome, Firefox). Press `Ctrl + P` (or right-click and select Print). Change the printer destination to **"Save as PDF"** and save the file. 

*Note: Exporting to HTML first and then printing to PDF is highly recommended over direct PDF export, as it prevents wide code blocks and interactive plots from being awkwardly cut off across printed pages.*

### Exporting Images and Histograms
The `interactive_rgb_overlay()` figure places its RGB legend beside the map and wraps long input filenames above the plots. The same layout is used for saved PNG and TIFF figures. Their filenames include the current color names in red, green, blue order, for example `sample_RGB_Overlay_sdd1_R-C-K_G-N-K_B-O-K.png`. Characters invalid in filenames are replaced with underscores.

Choose **ROI source** to select the SDD used for fitting independently of **Detector**, which selects the RGB map. For each RGB color, choose an emission line and click its **Fit Gaussian** button. The fit and displayed spectrum use the ROI source's whole-map spectrum and require its SDD energy calibration. A successful fit sets that color's name and energy ROI, and draws a dashed Gaussian on the spectrum. The energy ROI is applied to the map detector using its own calibration. `ROI ±σ` controls the fitted ROI half-width. A failed fit leaves the existing name and ROI unchanged; changing the ROI source clears the displayed fits without changing the ROIs, so refit as needed. Changing the map detector preserves the fits. Manual names and ROI limits remain available. A clean detector's ROI does not remove scatter from another detector's map.

The XRF spectrum is displayed on a logarithmic intensity axis. The RGB image is **not** log-scaled: each color is independently linearly normalized between its selected contrast percentiles. Inspect the fitted curves, particularly where emission lines overlap.

When you click **"Save All Images"** on the dashboard toolbar:
- High-resolution PNG and TIFF files are saved for every detector's representative energy map and stack average map.
- SDD map and histogram filenames include the current XRF ROI: for example, `_ROI_Ch30-50` in channel mode or `_ROI_1500.0-1700.0eV` with SDD energy calibration. MCC maps do not use the XRF ROI and retain their existing names.
- For a multi-energy stack, click **Refresh Plots** after changing the XRF ROI before saving images, so the stack-average map matches the ROI in its filename.
- In addition, a standalone high-resolution **Pixel Intensity Distribution Histogram** PNG is automatically saved for each detector (`<scan_name>_<detector>_Histogram.png`).
- On headless HPC/JupyterHub, **Save All Images** first shows an editable **Save folder** inside the notebook. The suggested destination is `<save_dir>/<scan_name>/Images`, with `raw` redirected to `preprocessed`; the scan-name component is not repeated if the save directory already has that name. This separates maps even when their HDF5 files share a directory. Change the path or folder name, then click **Save Images**; **Cancel** writes nothing. Missing folders are created only on confirmation, and the final absolute destination is shown in the export status and notebook output. `save_images=True` retains automatic export without prompting, using this map-specific default.
- Desktop exports retain the original `<save_dir>/Images` destination and one-click behavior.
- If any image in the set already exists, desktop export asks once for a suffix applied to every image; leave it blank to overwrite the set or cancel to save nothing. If the suffix also conflicts, a number is added to it for the whole set. Headless exports automatically choose an unused numbered suffix for the whole set.

### PyMca Analysis (XANES vs XRF)
On Windows, PyMca exports shorten default filenames when necessary to stay within the application's path-length limit. If the destination folder itself is too long, choose a shorter folder. Existing files are not renamed.

When you export data from the dashboard for use in PyMca, pay attention to the file suffix:

1. **_PCA-CA.h5 (XANES Stack):**
   - **Format:** 3D (Energy, Y, X).
   - **Use case:** Speciation, PCA, and Clustering.
   - **PyMca Step:** Right-click the dataset and select **"Load as 1D Stack"**. Go to **Plugins > Multivariate Analysis > PCA**.

2. **_Elemental_PyMca.h5 (XRF Hypercube):**
   - **Format:** 4D (Energy, Y, X, Channels).
   - **Use case:** Elemental peak fitting and quantification.
   - **PyMca Step:** Open the file in PyMca and navigate to the `full_4d_measurement` or `xrf_measurement`. This preserves all 256 channels so you can fit overlapping elements.

### Exporting to PowerPoint/Excel
The application supports direct clipboard exports for all interactive dashboards and clustering results. 
- **Images:** Simply **double-click** on any interactive plot (Map or Spectrum) to copy a high-resolution bitmap directly to your Windows clipboard. You can then paste it instantly into PowerPoint or Word.
- **Au Mesh I0 / TEY plots:** Copies include the top title and both left and right axis labels and scales when an external I0 overlay is displayed. After updating the code, restart the notebook kernel and rerun the plotting cells to use the corrected clipboard export.
- **Data:** Many modules also support copying the raw buffer data into Excel via dedicated "Copy Data" buttons (where available).
