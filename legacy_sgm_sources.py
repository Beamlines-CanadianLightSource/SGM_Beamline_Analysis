"""Adapters for the embedded SDD data in older SGM NeXus files."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True)
class LegacySDDSource:
    path: str
    dataset: str
    target_x: tuple = ()
    target_y: tuple = ()


def sdd_source_exists(source):
    return Path(source.path if isinstance(source, LegacySDDSource) else source).is_file()


def read_sdd_source(source):
    """Return one spectrum per position, preserving floating-point SDD values."""
    if not isinstance(source, LegacySDDSource):
        values = np.fromfile(source, dtype=np.uint32)
        return values[:values.size // 256 * 256].reshape(-1, 256)
    with h5py.File(source.path, "r") as handle:
        dataset = handle[source.dataset]
        values = dataset[:]
        if values.ndim == 2:
            return values
        if values.ndim != 3:
            raise ValueError(f"Unsupported SDD dataset shape: {dataset.shape}")
        if source.target_x and source.target_y:
            data = dataset.parent
            x, y = data["xp"][:], data["yp"][:]
            tx, ty = np.asarray(source.target_x), np.asarray(source.target_y)
            if not np.array_equal(x, tx) or not np.array_equal(y, ty):
                points = np.stack(np.meshgrid(tx, ty, indexing="ij"), axis=-1)
                values = RegularGridInterpolator(
                    (x, y), values, bounds_error=False, fill_value=np.nan
                )(points)
        return values.reshape(-1, values.shape[-1])


def legacy_map_metadata(path):
    """Return metadata for a single legacy scan, or None for another format."""
    with h5py.File(path, "r") as handle:
        entries = [
            (name, group) for name, group in handle.items()
            if isinstance(group, h5py.Group)
            and isinstance(group.get("data"), h5py.Group)
            and all(key in group["data"] for key in ("xp", "yp", "emission"))
            and any(key in group["data"] for key in ("sdd1", "sdd2", "sdd3", "sdd4"))
        ]
        if not entries:
            return None
        if len(entries) != 1:
            raise ValueError(f"Expected one legacy scan entry in {path}, found {len(entries)}")
        name, entry = entries[0]
        data = entry["data"]
        x, y = data["xp"][:], data["yp"][:]
        emission = data["emission"][:]
        detectors = [key for key in ("sdd1", "sdd2", "sdd3", "sdd4") if key in data]
        if emission.ndim != 1 or emission.size != 256 or not np.all(np.isfinite(emission)):
            raise ValueError(f"Expected 256 finite emission channels in {path}")
        if x.ndim != 1 or y.ndim != 1 or not x.size or not y.size:
            raise ValueError(f"Expected nonempty one-dimensional coordinates in {path}")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"Non-finite coordinates in {path}")
        shapes = {data[det].shape for det in detectors}
        grid_shape = (x.size, y.size, emission.size)
        point_shape = (x.size, emission.size)
        if shapes == {grid_shape}:
            gridded = True
            if not all(np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0) for axis in (x, y)):
                raise ValueError(f"Grid axes are not strictly monotonic in {path}")
        elif x.shape == y.shape and shapes == {point_shape}:
            gridded = False
        else:
            raise ValueError(f"SDD shapes {shapes} do not match coordinates in {path}")
        if "en" in data:
            energy_values = np.asarray(data["en"][()]).reshape(-1)
        elif "instrument/monochromator/en" in entry:
            energy_values = np.asarray(entry["instrument/monochromator/en"][()]).reshape(-1)
        else:
            energy_values = np.array([])
        if energy_values.size != 1:
            raise ValueError(f"Incident energy is missing or ambiguous in {path}")
        energy = float(energy_values[0])
        if not np.isfinite(energy):
            raise ValueError(f"Incident energy is not finite in {path}")
        sample = entry["sample/name"][()] if "sample/name" in entry else None
        if isinstance(sample, bytes):
            sample = sample.decode("utf-8")
        optional_values = {}
        for field, key, instrument_path in (
            ("exit_slit_gap", "exit_slit", "instrument/monochromator/exit_slit/exit_slit"),
            ("xps_z", "vaz", "instrument/v_aperture/vaz"),
        ):
            dataset = data.get(key)
            if dataset is None:
                dataset = entry.get(instrument_path)
            values = np.asarray(dataset[()]).reshape(-1) if dataset is not None else np.array([])
            if values.size == 1:
                try:
                    value = float(values[0])
                except (TypeError, ValueError):
                    raise ValueError(f"Invalid {key} value in {path}") from None
                optional_values[field] = value if np.isfinite(value) else None
            else:
                optional_values[field] = None
        for field, dataset_path in (("strip", "instrument/mirror/stripe"), ("command", "command")):
            dataset = entry.get(dataset_path)
            value = None
            if dataset is not None:
                values = np.asarray(dataset[()]).reshape(-1)
                if values.size != 1:
                    raise ValueError(f"Expected one {dataset_path} value in {path}")
                value = values[0]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                value = str(value).strip() or None
            optional_values[field] = value
        return {
            "path": str(Path(path).resolve()), "entry": name, "x": x, "y": y,
            "emission": emission, "detectors": detectors, "gridded": gridded,
            "energy": energy, "sample": str(sample) if sample else None,
            **optional_values,
        }


def build_legacy_pack(path, metadata, stack=False):
    """Build the existing analysis dictionary without altering the input files."""
    maps = [metadata]
    if stack:
        if not metadata["gridded"]:
            raise ValueError("A legacy stack requires a folder of gridded .h5 maps")
        maps = []
        for item in sorted(Path(path).parent.glob("*.h5")):
            item_metadata = legacy_map_metadata(item)
            if item_metadata is None or not item_metadata["gridded"]:
                raise ValueError(f"Not a gridded legacy map: {item}")
            maps.append(item_metadata)
    maps.sort(key=lambda item: item["energy"])
    first = maps[0]
    if len({item["energy"] for item in maps}) != len(maps):
        raise ValueError("Legacy stack contains duplicate incident energies")
    for item in maps:
        if (item["detectors"] != first["detectors"]
                or not np.array_equal(item["emission"], first["emission"])):
            raise ValueError(f"Inconsistent SDD detectors or emission axis in {item['path']}")
    if first["gridded"]:
        min_x = max(np.min(item["x"]) for item in maps)
        max_x = min(np.max(item["x"]) for item in maps)
        min_y = max(np.min(item["y"]) for item in maps)
        max_y = min(np.max(item["y"]) for item in maps)
        tx = first["x"][(first["x"] >= min_x) & (first["x"] <= max_x)]
        ty = first["y"][(first["y"] >= min_y) & (first["y"] <= max_y)]
        if tx.size < 2 or ty.size < 2:
            raise ValueError("Legacy stack grids do not have a usable common region")
        x, y = np.meshgrid(tx, ty, indexing="ij")
        x, y = x.ravel(), y.ravel()
        target_x, target_y = tuple(tx), tuple(ty)
    else:
        x, y = first["x"], first["y"]
        target_x, target_y = (), ()
    sdd_files = {
        detector: {
            item["energy"]: LegacySDDSource(
                item["path"], f"{item['entry']}/data/{detector}", target_x, target_y
            ) for item in maps
        } for detector in first["detectors"]
    }
    per_image_metadata = {
        item["energy"]: {key: item[key] for key in ("exit_slit_gap", "xps_z", "strip", "command")}
        for item in maps
    }
    common_metadata = {}
    for key in ("exit_slit_gap", "xps_z", "strip", "command"):
        values = [item[key] for item in maps]
        common_metadata[key] = values[0] if values[0] is not None and all(
            value == values[0] for value in values
        ) else "N/A"
    coordinates = (
        f"X: {np.min(x):.4f} to {np.max(x):.4f} mm, "
        f"Y: {np.min(y):.4f} to {np.max(y):.4f} mm"
    )
    pixel_size = "N/A"
    if first["gridded"] and len(target_x) > 1 and len(target_y) > 1:
        dx = np.median(np.abs(np.diff(target_x)))
        dy = np.median(np.abs(np.diff(target_y)))
        pixel_size = f"{dx * 1000:.2f} µm x {dy * 1000:.2f} µm (approximate)"
    return {
        "energies": np.array([item["energy"] for item in maps]),
        "representative_energy": maps[len(maps) // 2]["energy"],
        "Number of images": len(maps), "Energy Regions": "N/A",
        "x": x, "y": y, "nx": len(np.unique(x)), "ny": len(np.unique(y)),
        "scan_name": Path(path).stem, "sample_name": metadata["sample"] or "N/A",
        "coordinates": coordinates, "pixel_size": pixel_size,
        "image_size_x_mm": float(np.ptp(x)), "image_size_y_mm": float(np.ptp(y)),
        "pixel_size_x_um": round(dx * 1000, 2) if first["gridded"] else "N/A",
        "pixel_size_y_um": round(dy * 1000, 2) if first["gridded"] else "N/A",
        "legacy_metadata_per_image": per_image_metadata, **common_metadata,
        "sdd_files": sdd_files, "mcc_files": {}, "mcc_data": {},
        "mcc_channel_names": [], "legacy_emission_axis": first["emission"],
        "legacy_format": True, "legacy_gridded": first["gridded"],
        "legacy_resampled": bool(stack),
    }
