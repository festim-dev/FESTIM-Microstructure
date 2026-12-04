"""Numeric x-z sections and the native FESTIM-Microstructure EBSD handoff.

This module needs NumPy/SciPy only, until ``write_native`` is called in the
FESTIM environment. Section coordinates are (x, z, -y), with rows increasing z.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

SECTION_BASIS = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def make_section(
    spin,
    temperature,
    ever_melted,
    initial_spin,
    rotations,
    spacing,
    origin,
    deposition_start,
    melt_temperature=1928.0,
    *,
    allow_empty=False,
    window=None,
):
    """Extract an x-z window, defaulting to the full central plane.

    Arrays in the volume are indexed [x, y, z]. Native labels are [row=z,
    column=x]; grain zero denotes excluded pixels, never physical porosity.
    ``source_spin_by_grain`` includes a reserved zero row.
    Set ``allow_empty`` to retain the raw fields when no pixels are indexed.
    ``window`` selects (x slice, y index, z slice) in the original volume.
    """
    spin = np.asarray(spin)
    if spin.ndim != 3 or spin.dtype.kind not in "iu":
        raise ValueError("spin must be a 3D integer array")
    if any(np.shape(a) != spin.shape for a in (temperature, ever_melted, initial_spin)):
        raise ValueError("all volume arrays must have the same shape")
    rotations = np.asarray(rotations)
    if (
        rotations.ndim != 3
        or rotations.shape[1:] != (3, 3)
        or not np.isfinite(rotations).all()
        or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3))
        or not np.allclose(np.linalg.det(rotations), 1.0)
    ):
        raise ValueError("orientations must be proper rotation matrices")
    if spin.min() < 0 or spin.max() >= len(rotations):
        raise ValueError("spin values must index the orientation table")
    spacing, origin = np.asarray(spacing), np.asarray(origin)
    if (
        spacing.shape != (3,)
        or origin.shape != (3,)
        or not np.isfinite(spacing).all()
        or np.any(spacing <= 0)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("spacing and origin must contain three finite coordinates")
    if not 0 <= deposition_start < spin.shape[2]:
        raise ValueError("deposition_start is outside the volume")

    nx, ny, nz = spin.shape
    if window is None:
        window = (slice(None), ny // 2, slice(None))
    x_slice, y_index, z_slice = window
    x_start, x_stop, x_step = x_slice.indices(nx)
    z_start, z_stop, z_step = z_slice.indices(nz)
    if not (0 <= y_index < ny and x_start < x_stop and z_start < z_stop):
        raise ValueError("the x-z window must be nonempty and inside the volume")
    if (x_step, z_step) != (1, 1):
        raise ValueError("the x-z window must have consecutive voxels")

    raw = spin[window].T.copy()
    temp = np.asarray(temperature)[window].T.copy()
    melted = np.asarray(ever_melted, dtype=bool)[window].T.copy()
    deposition = np.broadcast_to(
        np.arange(z_start, z_stop)[:, None] >= deposition_start, raw.shape
    ).copy()
    indexed = melted & deposition & (raw > 0) & np.isfinite(temp)
    indexed &= temp < melt_temperature
    labels = np.zeros(raw.shape, dtype=np.int32)
    source_spins = [0]
    structure = ndimage.generate_binary_structure(2, 1)
    for source_spin in np.unique(raw[indexed]):
        pieces, count = ndimage.label(indexed & (raw == source_spin), structure)
        selected = pieces > 0
        labels[selected] = pieces[selected] + len(source_spins) - 1
        source_spins.extend([int(source_spin)] * count)
    source_spins = np.asarray(source_spins, dtype=np.int32)
    if len(source_spins) == 1 and not allow_empty:
        raise ValueError("the section contains no processed solid deposition pixels")

    original_rotations = rotations[source_spins[1:]]
    section_rotations = SECTION_BASIS @ original_rotations
    # SciPy returns (x,y,z,w); FESTIM-Microstructure uses (w,x,y,z).
    quats = np.empty((0, 4))
    if len(section_rotations):
        quats = Rotation.from_matrix(section_rotations).as_quat()[:, [3, 0, 1, 2]]
    quats = np.where(quats[:, :1] < 0, -quats, quats)
    lookup = np.vstack(([1.0, 0, 0, 0], quats))
    corner = origin - spacing / 2 + spacing * [x_start, y_index, z_start]
    return {
        "version": np.array(1),
        "labels": labels,
        "grain_quats": quats,
        "pixel_quats": lookup[labels],
        "indexed": indexed,
        "source_labels": labels.copy(),
        "crysym": np.array("cubic"),
        "vox": spacing[[0, 2]] * 1e6,
        "mesh_unit": np.array(1e-6),
        "spin_xz": raw,
        "initial_spin_xz": np.asarray(initial_spin)[window].T.copy(),
        "temperature_K": temp,
        "ever_melted": melted,
        "deposition_mask": deposition,
        "source_spin_by_grain": source_spins,
        "grain_rotation_matrices_original": original_rotations,
        "grain_rotation_matrices_section": section_rotations,
        "section_basis": SECTION_BASIS.copy(),
        "y_index": np.array(y_index),
        "y_coordinate_m": np.array(origin[1] + y_index * spacing[1]),
        "spacing_m": spacing[[0, 2]],
        "voxel_corner_origin_m": corner[[0, 2]],
        "array_axes": np.array("rows=z, columns=x; section frame=(x,z,-y)"),
        "deposition_start_index": np.array(deposition_start - z_start),
    }


def grain_statistics(section, output, *, layer_thickness_voxels=None):
    """Write per-piece morphology; small pieces remain in the exported map."""
    labels = section["labels"]
    dx, dz = section["spacing_m"] * 1e6
    x0, z0 = section["voxel_corner_origin_m"] * 1e6
    rows = []
    for grain_id, bounds in enumerate(ndimage.find_objects(labels), start=1):
        rr, cc = np.nonzero(labels[bounds] == grain_id)
        rr, cc = rr + bounds[0].start, cc + bounds[1].start
        points = np.column_stack(((cc + 0.5) * dx, (rr + 0.5) * dz))
        centred = points - points.mean(axis=0)
        covariance = centred.T @ centred / len(points)
        # Include each rectangular pixel's own second moment, also for singletons.
        covariance += np.diag([dx * dx, dz * dz]) / 12
        eigenvalues, vectors = np.linalg.eigh(covariance)
        aspect = np.sqrt(eigenvalues[1] / eigenvalues[0])
        angle = np.degrees(np.arccos(np.clip(abs(vectors[1, 1]), 0, 1)))
        rotation = section["grain_rotation_matrices_original"][grain_id - 1]
        texture_angle = np.degrees(np.arccos(np.clip(np.abs(rotation[2]).max(), 0, 1)))
        row = {
            "grain_id": grain_id,
            "source_spin": int(section["source_spin_by_grain"][grain_id]),
            "pixels": len(points),
            "area_um2": len(points) * dx * dz,
            "centroid_x_um": float(points[:, 0].mean() + x0),
            "centroid_z_um": float(points[:, 1].mean() + z0),
            "build_span_um": float((rr.max() - rr.min() + 1) * dz),
            "aspect_ratio": float(aspect),
            "major_axis_to_build_deg": float(angle),
            "cubic_100_to_build_deg": float(texture_angle),
        }
        if layer_thickness_voxels is not None:
            start = int(section["deposition_start_index"])
            first_layer = (rr.min() - start) // layer_thickness_voxels
            last_layer = (rr.max() - start) // layer_thickness_voxels
            row["nominal_layers_spanned"] = int(last_layer - first_layer + 1)
        rows.append(row)
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    resolved = [r for r in rows if r["pixels"] >= 4]
    pixel_counts = np.array([r["pixels"] for r in rows])
    stats = {
        "n_grain_pieces": len(rows),
        "n_single_pixel_pieces": int((pixel_counts == 1).sum()),
        "n_pieces_at_least_4_pixels": len(resolved),
        "median_pixels": float(np.median(pixel_counts)),
        "fraction_pixels_in_pieces_at_least_4_pixels": float(
            sum(r["pixels"] for r in resolved) / pixel_counts.sum()
        ),
        "median_aspect_ratio_at_least_4_pixels": (
            float(np.median([r["aspect_ratio"] for r in resolved]))
            if resolved
            else None
        ),
        "max_build_span_um": max(r["build_span_um"] for r in rows),
        "fraction_elongated_pieces_aligned_with_build": (
            float(
                np.mean(
                    [
                        r["major_axis_to_build_deg"] <= 15
                        for r in resolved
                        if r["aspect_ratio"] >= 1.5
                    ]
                )
            )
            if any(r["aspect_ratio"] >= 1.5 for r in resolved)
            else None
        ),
        "area_weighted_mean_cubic_100_to_build_deg": float(
            np.average(
                [r["cubic_100_to_build_deg"] for r in rows], weights=pixel_counts
            )
        ),
        "morphology_note": (
            "Resolved statistics use pieces of at least 4 pixels; "
            "no small grains were removed. Angles describe the section; "
            "pieces can be truncated by the section or analysis mask."
        ),
    }
    if layer_thickness_voxels is not None:
        stats["n_resolved_pieces_spanning_multiple_nominal_layers"] = sum(
            r["nominal_layers_spanned"] > 1 for r in resolved
        )
        stats["max_nominal_layers_spanned"] = max(
            r["nominal_layers_spanned"] for r in rows
        )
    return stats


def native_ebsd_api():
    """Load the native reader and writer from the selected FESTIM environment."""
    try:
        from festim_microstructure.ebsd.archive import EbsdData, read_ebsd, write_ebsd
    except ModuleNotFoundError as exc:
        if exc.name != "festim_microstructure.ebsd.archive":
            raise
        from festim_microstructure.formats.ebsd import EbsdData, read_ebsd, write_ebsd
    return EbsdData, read_ebsd, write_ebsd


def write_native(section_path, output_path):
    """Use the actual FESTIM writer/reader and independently check conventions."""
    with np.load(section_path, allow_pickle=False) as archive:
        section = dict(archive)
    if not bool(section.get("simulation_complete", True)):
        raise ValueError(
            "An incomplete simulation cannot become a native import archive"
        )
    from festim_microstructure.ebsd.orientation import euler_bunge_to_quat

    EbsdData, read_ebsd, write_ebsd = native_ebsd_api()

    keys = ("labels", "grain_quats", "vox", "pixel_quats", "indexed", "source_labels")
    data = EbsdData(**{key: section[key] for key in keys}, crysym="cubic")
    write_ebsd(output_path, data)
    back = read_ebsd(output_path)
    for name in keys:
        np.testing.assert_array_equal(getattr(back, name), getattr(data, name))
    rebuilt = Rotation.from_quat(back.grain_quats[:, [1, 2, 3, 0]]).as_matrix()
    expected = SECTION_BASIS @ section["grain_rotation_matrices_original"]
    np.testing.assert_allclose(rebuilt, expected, atol=1e-12)
    # This also verifies the package's own Euler/quaternion convention, rather
    # than relying on SciPy's interpretation alone.
    angles = Rotation.from_matrix(expected).as_euler("ZXZ")
    q = euler_bunge_to_quat(*angles.T, degrees=False)
    dot = np.abs(np.einsum("ij,ij->i", q, back.grain_quats))
    np.testing.assert_allclose(dot, 1.0, atol=1e-12)
    np.testing.assert_array_equal(
        section["source_spin_by_grain"][back.labels][back.indexed],
        section["spin_xz"][back.indexed],
    )
    np.testing.assert_allclose(
        np.array(back.extent) * float(section["mesh_unit"]),
        np.array(back.labels.shape[::-1]) * section["spacing_m"],
        rtol=1e-12,
        atol=1e-15,
    )
    check = {
        "native_archive": str(Path(output_path).resolve()),
        "n_grains": back.ncells,
        "indexed_pixels": int(back.indexed.sum()),
        "shape_rows_z_columns_x": list(back.labels.shape),
        "vox_um": list(back.vox),
        "mesh_unit": 1e-6,
        "extent_m": (np.array(back.extent) * 1e-6).tolist(),
        "maximum_rotation_matrix_error": float(np.abs(rebuilt - expected).max()),
        "native_round_trip_exact": True,
        "source_spin_lookup_exact": True,
        "frame": "(x,z,-y), right handed; original matrices retained in slice_xz.npz",
    }
    Path(output_path).with_suffix(".validation.json").write_text(
        json.dumps(check, indent=2, allow_nan=False) + "\n"
    )
    return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--slice", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.preflight:
        assert all(callable(api) for api in native_ebsd_api())
        print("FESTIM-Microstructure native archive API available", flush=True)
    elif args.slice and args.output:
        print(json.dumps(write_native(args.slice, args.output), allow_nan=False))
    else:
        parser.error("pass --preflight, or both --slice and --output")
