"""Chen et al. (2023), Fig. 13(b): tungsten single-track wall baseline.

Run in the FESTIM-Microstructure environment with Materialite and CuPy installed:
    python examples/am_multilayer.py

The default is the ten-layer wall. Outputs are under
examples/results/am_multilayer/. No graphical display is needed.
"""

import argparse
import gc
import importlib.metadata
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/materialite-multilayer-matplotlib")

import cupy as cp
import matplotlib as mpl
import numpy as np
from am_slice import grain_statistics, make_section
from materialite import Material, get_ipf_colors
from materialite.models.convolution_microstructure_model import (
    ConvolutionMicrostructureGPUModel,
    LaserBeam,
)
from materialite.tensor import Orientation
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

mpl.use("Agg")

# Chen et al., §2.1, Table 1 and Fig. 13(b), https://doi.org/10.1016/j.matdes.2023.112363
REFERENCE = "Chen et al. (2023), Figure 13(b), leftmost IPF panel"
REFERENCE_DOI = "10.1016/j.matdes.2023.112363"
REFERENCE_LAYERS = 10
LASER_POWER_W = 300.0
SCAN_SPEED_M_S = 0.4
LAYER_THICKNESS_M = 25e-6
BEAM_SPOT_DIAMETER_M = 100e-6
ACTIVE_DEPTH_M = 300e-6
LAYER_DWELL_S = 0.001  # Assumed laser-off return and layer-change time.
COOLING_TAIL_S = 0.002
BEAM_DEPTH_M = 30e-6  # Effective Gaussian depth inherited from the NASA example.

# Chen et al., §2.3 and Table 2. Use the 3000 K solid values because the
# convolution solver uses constant conductivity and heat capacity. Absorptivity
# is Chen's FE powder value, applied here as an effective heat-input factor.
INITIAL_TEMPERATURE_K = 22.0 + 273.15
CONDUCTIVITY_W_M_K = 85.0
SPECIFIC_HEAT_J_KG_K = 195.0  # Table 2 values interpreted as J/(kg K).
ABSORPTIVITY = 0.68

# NASA Space Nuclear Propulsion Material Property Handbook, §3.2.1, p. 137.
# https://ntrs.nasa.gov/api/citations/20240004217/downloads/SNP-HDBK-0008_SNP-Material-Handbook.pdf
DENSITY_KG_M3 = 19_250.0
MOLAR_MASS_KG_MOL = 0.18384
MELT_TEMPERATURE_K = 3695.0
BOILING_TEMPERATURE_K = 5828.0
HEAT_OF_FUSION_J_MOL = 35_000.0
HEAT_OF_VAPOR_J_MOL = 800_000.0


class RunBudgetExceeded(RuntimeError):
    """A partial state is diagnostic only and must not become a native archive."""


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class ObservedModel(ConvolutionMicrostructureGPUModel):
    """Observe the existing solver without changing its evolution rules."""

    def __init__(self, *, deadline, probe_steps, **kwargs):
        super().__init__(**kwargs)
        self.deadline = deadline
        self.started = time.monotonic()
        self.last_log = self.started
        self.layer_statistics = {}
        self.probe_steps = probe_steps
        self.surface_temperature_probes = []
        self.peak_gpu_pool_bytes = 0

    def _save_fields(self):
        if self.time_step == 0:
            self.ever_melted = cp.zeros(
                tuple(self.domain.original_dimensions), dtype=bool
            )
        self.ever_melted |= self._temperature.original_set >= self.melt_temperature
        if self.time_step in self.probe_steps:
            layer, phase, top_voxel = self.probe_steps[self.time_step]
            nx, ny, _ = self.domain.original_dimensions
            surface_temperature = self._temperature.original_set[
                nx // 2, ny // 2, top_voxel
            ].item()
            self.surface_temperature_probes.append(
                {
                    "layer": layer,
                    "phase": phase,
                    "time_s": self.time - self.dt,
                    "temperature_K": (
                        surface_temperature
                        if np.isfinite(surface_temperature)
                        else None
                    ),
                }
            )
        super()._save_fields()
        self.peak_gpu_pool_bytes = max(
            self.peak_gpu_pool_bytes, cp.get_default_memory_pool().total_bytes()
        )
        now = time.monotonic()
        if self.time_step:
            layer = str(int(self.current_layer) + 1)
            if layer not in self.layer_statistics:
                self.layer_statistics[layer] = {
                    "first_step": self.time_step,
                    "elapsed_at_first_step_s": now - self.started,
                    "steps": 0,
                }
            item = self.layer_statistics[layer]
            item["steps"] += 1
            item["elapsed_at_last_step_s"] = now - self.started
        if now - self.last_log >= 10 or self.time_step == self.time_steps:
            print(
                json.dumps(
                    {
                        "step": self.time_step,
                        "total": self.time_steps,
                        "layer": int(self.current_layer) + 1,
                        "elapsed_s": round(now - self.started, 2),
                        "cpu_peak_GiB": round(
                            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            / 1024**2,
                            3,
                        ),
                        "gpu_pool_peak_GiB": round(
                            self.peak_gpu_pool_bytes / 1024**3, 3
                        ),
                    }
                ),
                flush=True,
            )
            self.last_log = now
        if now >= self.deadline:
            raise RunBudgetExceeded("The agreed simulation runtime budget was reached")


def make_wall_path(material, n_layers, z_start_voxels):
    """Build one +y exposure at fixed x per layer, with laser-off returns."""
    layer_voxels = round(LAYER_THICKNESS_M / material.spacing[2])
    laser = LaserBeam(
        material,
        laser_power=LASER_POWER_W,
        laser_velocity=SCAN_SPEED_M_S,
        beam_x_radius=BEAM_SPOT_DIAMETER_M / 2,
        beam_y_radius=BEAM_SPOT_DIAMETER_M / 2,
        beam_z_radius=BEAM_DEPTH_M,
        num_layers=n_layers,
        z_start=z_start_voxels,
        layer_thickness=layer_voxels,
        rotation_angle_increment=0.0,
        time_between_scans=0.0,
        time_between_layers=LAYER_DWELL_S,
        T_ref=INITIAL_TEMPERATURE_K,
    )
    track_length = laser.y_voxels * laser.dx
    travel_time = track_length / laser.laser_velocity
    scan_steps = int(np.ceil(travel_time / laser.dt))
    scan_dt = travel_time / scan_steps
    y_start = material.origin[1] - material.spacing[1] / 2
    y_scan = y_start + (np.arange(scan_steps) + 0.5) * scan_dt * laser.laser_velocity
    dwell_steps = int(np.ceil(LAYER_DWELL_S / laser.minimum_time_step))
    cooling_steps = int(np.ceil(COOLING_TAIL_S / laser.minimum_time_step))

    # The solver starts with dt=0 and reserves the last two entries.
    y = [np.array([y_start])]
    z = [np.array([z_start_voxels * laser.dx])]
    layer = [np.zeros(1, dtype=int)]
    power = [np.zeros(1)]
    dt = [np.zeros(1)]
    for i in range(n_layers):
        last_layer = i == n_layers - 1
        off_steps = cooling_steps + 2 if last_layer else dwell_steps
        block_size = scan_steps + off_steps
        y.append(np.r_[y_scan, np.full(off_steps, y_scan[-1])])
        z.append(np.full(block_size, (z_start_voxels + i * layer_voxels) * laser.dx))
        layer.append(np.full(block_size, i))
        power.append(np.r_[np.full(scan_steps, laser.laser_power), np.zeros(off_steps)])
        dt.append(
            np.r_[
                np.full(scan_steps, scan_dt),
                np.full(off_steps, laser.minimum_time_step),
            ]
        )
    y = np.concatenate(y)
    layer = np.concatenate(layer)
    laser.dt_step = np.concatenate(dt)
    laser.import_beam_path(
        np.full(y.size, material.origin[0] + material.sizes[0] / 2),
        y,
        np.concatenate(z),
        np.cumsum(laser.dt_step),
        np.concatenate(power),
        layer.copy(),
        layer,
    )
    return laser


def plot_section(section, ipf_colors, path, n_layers):
    """Use 2D Matplotlib throughout, avoiding the WSL VTK renderer issue."""
    labels = section["labels"]
    corner = section["voxel_corner_origin_m"] * 1e6
    length = np.array(labels.shape[::-1]) * section["spacing_m"] * 1e6
    extent = [corner[0], corner[0] + length[0], corner[1], corner[1] + length[1]]
    masks = section["ever_melted"].astype(np.uint8)
    masks[section["indexed"]] = 2
    ipf = ipf_colors[section["spin_xz"]].copy()
    ipf[~section["indexed"]] = [0.85, 0.85, 0.85]
    rng = np.random.default_rng(42)
    grain_colors = np.vstack(([0.85, 0.85, 0.85], rng.random((int(labels.max()), 3))))
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
    panels = (
        (section["initial_spin_xz"], "Initial spins", "turbo"),
        (section["spin_xz"], "Final spins (includes untouched material)", "turbo"),
        (labels, "Connected processed grain pieces", ListedColormap(grain_colors)),
        (ipf, "IPF referenced to build direction z", None),
        (masks, "0 untouched / 1 melted outside selection / 2 selected", "viridis"),
        (section["temperature_K"], "Final temperature (K)", "inferno"),
    )
    deposition_start = int(section["deposition_start_index"])
    z_base = corner[1] + deposition_start * section["spacing_m"][1] * 1e6
    for ax, (values, title, cmap) in zip(axes.flat, panels, strict=True):
        im = ax.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set(title=title, xlabel="x (µm)", ylabel="z / build direction (µm)")
        if values.ndim == 2:
            fig.colorbar(im, ax=ax, shrink=0.7)
        for height in z_base + np.arange(n_layers + 1) * LAYER_THICKNESS_M * 1e6:
            ax.axhline(height, color="white", linewidth=0.35, alpha=0.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    # A compact image suitable for inspecting the morphology on its own.
    fig, ax = plt.subplots(figsize=(4, 6), constrained_layout=True)
    ax.imshow(
        ipf[deposition_start:],
        origin="lower",
        extent=[extent[0], extent[1], 0, extent[3] - z_base],
        interpolation="nearest",
        aspect="equal",
    )
    ax.set(
        xlabel="Transverse distance x (µm)",
        ylabel="Height above preprinted base (µm)",
        title=f"Tungsten single-track wall\n{n_layers} layers, IPF-z",
    )
    columns = np.flatnonzero(section["indexed"].any(axis=0))
    dx_um = section["spacing_m"][0] * 1e6
    ax.set_xlim(
        corner[0] + max(0, columns[0] - 4) * dx_um,
        corner[0] + min(labels.shape[1], columns[-1] + 5) * dx_um,
    )
    fig.savefig(path.with_name("slice_xz_ipf.png"), dpi=200)
    plt.close(fig)


def run_one(args, n_layers, deadline):
    started = time.monotonic()
    output = args.output / f"layers_{n_layers:02d}"
    output.mkdir(parents=True, exist_ok=False)
    layer_voxels = args.voxels_per_layer
    dx = LAYER_THICKNESS_M / layer_voxels
    nz = args.z_start_voxels + (n_layers - 1) * layer_voxels
    dims = (args.x_voxels, args.y_voxels, nz)
    deposition_start = args.z_start_voxels - layer_voxels
    rng = np.random.default_rng(args.seed)
    material = Material(dimensions=dims, spacing=[dx] * 3, origin=[dx / 2] * 3)
    initial_spin = rng.integers(1, 10000, material.num_points, dtype=np.int32)
    material = material.create_fields(
        {
            "temperature": np.full(material.num_points, INITIAL_TEMPERATURE_K),
            "spin": initial_spin,
        }
    )
    orientations = Orientation.random(10000, rng=rng)
    orientations[0] = Orientation.identity()
    laser = make_wall_path(material, n_layers, args.z_start_voxels)
    steps = len(laser.x_pos) - 2  # The model reserves the final two path entries.
    probe_steps = {}
    for i in range(n_layers):
        layer_steps = np.flatnonzero(laser.layer_number[:steps] == i)
        exposed = layer_steps[laser.beam_power[layer_steps] > 0]
        top_voxel = args.z_start_voxels + i * layer_voxels - 1
        probe_steps[int(exposed[len(exposed) // 2]) + 1] = (
            i + 1,
            "mid_scan",
            top_voxel,
        )
        probe_steps[int(layer_steps[-1]) + 1] = (i + 1, "end_cooling", top_voxel)
    volumetric_heat_capacity = SPECIFIC_HEAT_J_KG_K * DENSITY_KG_M3
    thermophysical_props = {
        "thermal_diffusivity": CONDUCTIVITY_W_M_K / volumetric_heat_capacity,
        "volumetric_specific_heat": volumetric_heat_capacity,
        "power_absorptivity": ABSORPTIVITY,
        "melt_temperature": MELT_TEMPERATURE_K,
    }
    moles_per_m3 = DENSITY_KG_M3 / MOLAR_MASS_KG_MOL
    enthalpy_props = {
        "vapor_temperature": BOILING_TEMPERATURE_K,
        "heat_of_fusion": HEAT_OF_FUSION_J_MOL * moles_per_m3,
        "heat_of_vapor": HEAT_OF_VAPOR_J_MOL * moles_per_m3,
        "melt_range": 25.0,  # Numerical latent-heat intervals from the NASA example.
        "vapor_range": 10.0,
    }
    model = ObservedModel(
        deadline=deadline,
        probe_steps=probe_steps,
        save_history=True,
        save_frequency=steps + 1,
        time_steps=steps,
        z_range=round(ACTIVE_DEPTH_M / dx),
        initial_temperature=INITIAL_TEMPERATURE_K,
        seed=args.seed,
        max_spin=10000,
        orientations=orientations,
        adjust_xy_radii_multiple=3,
        adjust_xy_extra_voxels=0,
        progress_bar=False,
        thermophysical_props=thermophysical_props,
        enthalpy_props=enthalpy_props,
    )
    report = {
        "reference": REFERENCE,
        "reference_doi": REFERENCE_DOI,
        "matches_reference_layer_count": n_layers == REFERENCE_LAYERS,
        "requested_layers": n_layers,
        "dimensions_xyz": list(dims),
        "seed": args.seed,
        "spacing_m": [dx] * 3,
        "domain_extent_m": [n * dx for n in dims],
        "domain_voxels": int(material.num_points),
        "deposition_start_index": deposition_start,
        "nominal_deposited_height_m": n_layers * LAYER_THICKNESS_M,
        "substrate_height_m": deposition_start * dx,
        "requested_steps": steps,
        "cooling_tail_s": COOLING_TAIL_S,
        "parameters": {
            "laser_power_W": laser.laser_power,
            "laser_velocity_m_s": laser.laser_velocity,
            "tracks_per_layer": 1,
            "track_direction": "+y",
            "track_length_m": args.y_voxels * dx,
            "layer_thickness_m": LAYER_THICKNESS_M,
            "layer_rotation_deg": 0,
            "beam_radii_m": [
                laser.beam_x_radius,
                laser.beam_y_radius,
                laser.beam_z_radius,
            ],
            "time_between_layers_s": LAYER_DWELL_S,
            "active_depth_voxels": model.z_range,
            "active_depth_m": model.z_range * dx,
            "initial_temperature_K": INITIAL_TEMPERATURE_K,
            "density_kg_m3": DENSITY_KG_M3,
            "specific_heat_J_kg_K": SPECIFIC_HEAT_J_KG_K,
            "conductivity_W_m_K": CONDUCTIVITY_W_M_K,
            "thermophysical_props": thermophysical_props,
            "enthalpy_props": enthalpy_props,
        },
        "software": {
            "cupy": cp.__version__,
            **{
                name: importlib.metadata.version(name)
                for name in ("materialite", "numpy", "scipy", "numba")
            },
        },
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "scope": (
            "Local morphology benchmark with a synthetic preprinted base "
            "and effective heat source"
        ),
    }
    save_json(output / "configuration.json", report)
    print(
        json.dumps(
            {
                "starting_layers": n_layers,
                "dimensions": dims,
                "steps": steps,
                "output": str(output),
            }
        ),
        flush=True,
    )
    complete = True
    simulation_started = time.monotonic()
    try:
        result = model.run(material, laser, "temperature", "spin")
    except RunBudgetExceeded as exc:
        complete = False
        report["stop_reason"] = str(exc)
        result = model._finalize_material(material, "temperature", "spin")
        model._clear_gpu_fields()
    report["simulation_runtime_s"] = time.monotonic() - simulation_started
    spin = result.fields["spin"].to_numpy(dtype=np.int32).reshape(dims)
    temperature = result.fields["temperature"].to_numpy().reshape(dims)
    ever = cp.asnumpy(model.ever_melted)
    model.ever_melted = None
    report.update(
        complete=complete,
        completed_steps=model.time_step,
        visited_layers=sorted(int(k) for k in model.layer_statistics),
        layer_statistics=model.layer_statistics,
        padded_dimensions_xyz=np.asarray(model.domain.super_dimensions).tolist(),
        padded_extent_m=(np.asarray(model.domain.super_dimensions) * dx).tolist(),
        surface_temperature_probes=model.surface_temperature_probes,
        peak_host_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        observed_peak_gpu_pool_GiB=model.peak_gpu_pool_bytes / 1024**3,
        history_snapshots=len(result.state["temperature_history"]),
        finite_temperatures=bool(np.isfinite(temperature).all()),
        maximum_final_temperature_K=(
            float(temperature.max()) if np.isfinite(temperature).all() else None
        ),
        liquid_voxels=int((spin == 0).sum()),
        liquid_processed_deposition_voxels=int(
            ((spin == 0) & ever)[:, :, deposition_start:].sum()
        ),
        melted_fraction_by_z=ever.mean(axis=(0, 1)).tolist(),
    )
    np.savez_compressed(
        output / "volume.npz",
        version=np.array(1),
        spin_xyz=spin,
        temperature_K_xyz=temperature,
        ever_melted_xyz=ever,
        initial_spin_xyz=initial_spin.reshape(dims),
        spacing_m=material.spacing,
        voxel_centre_origin_m=material.origin,
        rotation_matrix_by_spin=orientations.rotation_matrix,
        bunge_euler_rad_by_spin=orientations.euler_angles,
        deposition_start_index=np.array(deposition_start),
        layer_thickness_m=np.array(LAYER_THICKNESS_M),
        melt_temperature_K=np.array(MELT_TEMPERATURE_K),
        complete=np.array(complete),
        completed_steps=np.array(model.time_step),
        requested_steps=np.array(steps),
        array_axes=np.array("xyz; origin is the centre of voxel [0,0,0]"),
    )
    try:
        section = make_section(
            spin,
            temperature,
            ever,
            initial_spin.reshape(dims),
            orientations.rotation_matrix,
            material.spacing,
            material.origin,
            deposition_start,
            melt_temperature=MELT_TEMPERATURE_K,
        )
        section["simulation_complete"] = np.array(complete)
        section["completed_steps"] = np.array(model.time_step)
        section["requested_steps"] = np.array(steps)
        section["layer_thickness_m"] = np.array(LAYER_THICKNESS_M)
        section["melt_temperature_K"] = np.array(MELT_TEMPERATURE_K)
        np.savez_compressed(output / "slice_xz.npz", **section)
        report["morphology"] = grain_statistics(
            section, output / "grains.csv", layer_thickness_voxels=layer_voxels
        )
        wall = section["indexed"][deposition_start:]
        widths_um = wall.sum(axis=1) * dx * 1e6
        indexed_layers = wall.reshape(n_layers, layer_voxels, -1).any(axis=(1, 2))
        melted_base_rows = np.flatnonzero(
            section["ever_melted"][:deposition_start].any(axis=1)
        )
        report["section"] = {
            "y_index": int(section["y_index"]),
            "y_coordinate_m": float(section["y_coordinate_m"]),
            "shape_rows_z_columns_x": list(section["labels"].shape),
            "indexed_width_by_deposition_row_um": widths_um.tolist(),
            "median_indexed_width_um": float(np.median(widths_um[widths_um > 0])),
            "maximum_melt_penetration_into_base_um": (
                float((deposition_start - melted_base_rows[0]) * dx * 1e6)
                if melted_base_rows.size
                else 0.0
            ),
            "indexed_layers": (np.flatnonzero(indexed_layers) + 1).tolist(),
            "processed_solid_deposition_fraction": float(
                section["indexed"].sum() / section["deposition_mask"].sum()
            ),
            "ever_melted_deposition_fraction": float(
                (section["ever_melted"] & section["deposition_mask"]).sum()
                / section["deposition_mask"].sum()
            ),
            "excluded_pixels_are": (
                "Untouched, substrate, or unresolved material; not physical pores"
            ),
        }
        colors = get_ipf_colors(
            direction=[0, 0, 1], orientations=orientations, unit_cell="bcc"
        )
        colors[0] = 0
        plot_section(
            section,
            colors,
            output / "slice_xz_diagnostics.png",
            n_layers,
        )
        ready = (
            complete
            and model.time_step == steps
            and report["visited_layers"] == list(range(1, n_layers + 1))
            and report["finite_temperatures"]
            and report["liquid_processed_deposition_voxels"] == 0
            and bool(indexed_layers.all())
        )
        if ready:
            native = subprocess.run(
                [
                    str(args.festim_python),
                    str(Path(__file__).with_name("am_slice.py")),
                    "--slice",
                    str(output / "slice_xz.npz"),
                    "--output",
                    str(output / "slice_xz-ebsd.npz"),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            report["native_validation"] = json.loads(native.stdout)
            if native.stderr:
                (output / "native_validation.log").write_text(native.stderr)
        report["native_archive_ready"] = ready
    except (ValueError, subprocess.SubprocessError) as exc:
        report["native_archive_ready"] = False
        report["export_error"] = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            (output / "native_validation.log").write_text(
                exc.stdout + "\n" + exc.stderr
            )
    report["total_runtime_s"] = time.monotonic() - started
    save_json(output / "report.json", report)
    print(
        json.dumps(
            {
                "finished_layers": n_layers,
                "complete": complete,
                "native_archive_ready": report["native_archive_ready"],
                "runtime_s": round(report["total_runtime_s"], 2),
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[REFERENCE_LAYERS])
    parser.add_argument(
        "--footprint", type=int, default=100, help="Voxels in both x and y"
    )
    parser.add_argument(
        "--x-voxels", type=int, help="Override the transverse voxel count"
    )
    parser.add_argument(
        "--y-voxels", type=int, help="Override the scan direction voxel count"
    )
    parser.add_argument("--voxels-per-layer", type=int, default=5)
    parser.add_argument(
        "--z-start-voxels",
        type=int,
        default=40,
        help="Base and first layer height in voxels",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-seconds", type=float, default=900)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "am_multilayer",
    )
    parser.add_argument(
        "--festim-python",
        type=Path,
        default=Path(sys.executable),
        help="Python for native EBSD validation (default: the active interpreter)",
    )
    args = parser.parse_args()
    if args.x_voxels is None:
        args.x_voxels = args.footprint
    if args.y_voxels is None:
        args.y_voxels = args.footprint
    if (
        min(args.x_voxels, args.y_voxels) < 3
        or args.voxels_per_layer < 1
        or args.z_start_voxels <= args.voxels_per_layer
        or not np.isfinite(args.budget_seconds)
        or args.budget_seconds <= 0
        or any(n < 1 for n in args.layers)
        or args.layers != sorted(set(args.layers))
    ):
        parser.error(
            "Use positive increasing layer counts, x/y >= 3, "
            "a base at least one voxel thick and a positive budget"
        )
    args.output = args.output.resolve()
    args.festim_python = args.festim_python.resolve()
    if not args.festim_python.is_file():
        parser.error(
            "Pass --festim-python pointing to the FESTIM-Microstructure environment"
        )
    if any((args.output / f"layers_{n:02d}").exists() for n in args.layers):
        parser.error(
            "Output already contains a requested layer run. Choose a new --output."
        )
    subprocess.run(
        [
            str(args.festim_python),
            str(Path(__file__).with_name("am_slice.py")),
            "--preflight",
        ],
        check=True,
        timeout=120,
    )
    cp.cuda.runtime.getDeviceProperties(0)
    args.output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.budget_seconds
    reports, skipped = [], []
    for n_layers in args.layers:
        remaining = deadline - time.monotonic()
        if reports:
            last = reports[-1]
            estimate = (
                1.1 * last["total_runtime_s"] * n_layers / last["requested_layers"]
            )
            if not last["native_archive_ready"] or estimate > remaining:
                skipped.append(
                    {
                        "layers": n_layers,
                        "remaining_budget_s": max(0, remaining),
                        "conservative_estimate_s": estimate,
                        "reason": (
                            "Review the first result or allow a larger runtime budget"
                        ),
                    }
                )
                break
        report = run_one(args, n_layers, deadline)
        reports.append(report)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        if not report["complete"]:
            break
    save_json(
        args.output / "summary.json",
        {"budget_seconds": args.budget_seconds, "runs": reports, "skipped": skipped},
    )
    return 0 if reports and all(r["native_archive_ready"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
