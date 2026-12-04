"""Simulate a side-wall IPF map for Wu et al. (2026), Fig. 12e.

Run in the FESTIM-Microstructure environment with Materialite and CUDA:
    python examples/am_multilayer_wu.py

Wu et al. used a 5 mm cube and mapped an 800 by 600 µm area at a 1 µm EBSD
step. This example defaults to a 1.0 by 0.5 mm footprint, 40 deposited layers,
and a 10 µm grid. The map is taken half a voxel inside one side and coloured
by build direction. The experimental map's exact location and IPF reference
direction are unspecified. The initial grains are synthetic and the model
uses Materialite's default grain kinetics. The run also exports interactive
spin and IPF views of the full domain. Press Q in each PyVista window to
save its current view.
The voxel fields and side-wall window are saved as volume.npz and slice_xz.npz.
https://doi.org/10.3390/met16070741
"""

import argparse
from pathlib import Path

import numpy as np
from am_multilayer import (
    IPF_DIRECTION,
    IPF_SYMMETRY,
    MeltTrackingModel,
    save_domain_html,
    save_simulation_archives,
)
from materialite import Material, get_ipf_colors
from materialite.models.convolution_microstructure_model import LaserBeam
from materialite.tensor import Orientation
from matplotlib import pyplot as plt

OUTPUT = (  # Output PNG path.
    Path(__file__).resolve().parent / "results" / "am_multilayer_wu" / "ipf_bd.png"
)

# Wu et al., Sections 2 and 3, Figures 2 and 12e.
POWER_W = 160.0  # Laser power (W).
SPEED_M_S = 0.3  # Laser scan speed (m/s).
SPOT_DIAMETER_M = 100e-6  # Laser spot diameter (m).
HATCH_M = 50e-6  # Centre-to-centre spacing between scan tracks (m).
LAYER_M = 20e-6  # Deposited layer thickness (m).
LAYER_ROTATION_DEG = 67.0  # Hatch rotation between layers (degrees).
REMELTED_LAYERS = 10  # Number of initial layers to remelt (layers).
REMELTS = 3  # Extra raster passes per remelted layer (passes).
DENSITY_KG_M3 = 19_350.0  # Tungsten mass density (kg/m³).
SPECIFIC_HEAT_J_KG_K = 132.0  # Tungsten specific heat capacity (J/(kg K)).
CONDUCTIVITY_W_M_K = 160.0  # Tungsten thermal conductivity (W/(m K)).
MELT_K = 3695.0  # Tungsten melting temperature (K).

# Unreported settings. Use a cold substrate and a short effective layer
# cooldown for the local window. Repeat the same raster for each remelt.
SUBSTRATE_M = 300e-6  # Simulated substrate thickness (m).
INITIAL_TEMPERATURE_K = 295.15  # Initial material temperature (K).
BEAM_DEPTH_M = 30e-6  # Vertical Gaussian heat-source radius (m).
ABSORPTIVITY = 0.68  # Effective absorbed-power fraction from Chen (unitless).
TURNAROUND_S = 0.1e-3  # Laser-off interval between tracks (s).
REMELT_DELAY_S = 1e-3  # Laser-off interval between passes on one layer (s).
LAYER_COOLDOWN_S = 50e-3  # Laser-off cooldown after each layer (s).


def hatch_tracks(footprint, angle_deg):
    """Clip a rotated serpentine raster to the rectangular footprint."""
    a = np.deg2rad(angle_deg)
    along = np.array([np.cos(a), np.sin(a)])
    across = np.array([-along[1], along[0]])
    half = footprint / 2
    width = 2 * (np.abs(across) @ half)
    count = max(1, int(np.ceil(width / HATCH_M - 1e-10)))
    offsets = (np.arange(count) - (count - 1) / 2) * HATCH_M
    varying = np.abs(along) > 1e-12
    half = half[varying]

    for track, offset in enumerate(offsets):
        point = offset * across
        sides = (np.stack((-half, half)) - point[varying]) / along[varying]
        low = sides.min(axis=0).max()
        high = sides.max(axis=0).min()
        if high > low:
            limits = np.array([low, high] if track % 2 == 0 else [high, low])
            yield point + limits[:, None] * along + footprint / 2


def make_scan_path(material, footprint, n_layers, base_planes, layer_planes):
    """Pack scan midpoints, remelts and laser-off intervals for Materialite."""
    dx = material.spacing[0]
    laser = LaserBeam(
        material,
        beam_x_radius=SPOT_DIAMETER_M / 2,
        beam_y_radius=SPOT_DIAMETER_M / 2,
        beam_z_radius=BEAM_DEPTH_M,
        laser_power=POWER_W,
        laser_velocity=SPEED_M_S,
        layer_thickness=layer_planes,
        num_layers=n_layers,
        T_ref=INITIAL_TEMPERATURE_K,
    )
    advance = min(2 * dx, 20e-6)
    dt_scan = advance / SPEED_M_S
    # Columns are x, y, z, dt, power, scan ID and layer ID.
    blocks = [np.array([[0, 0, (base_planes + layer_planes) * dx, 0, 0, 0, 0]])]

    def laser_off(duration):
        # Resolve the onset of cooling with small steps and grow later steps.
        count = int(np.ceil(np.log2(1 + duration / dt_scan)))
        steps = np.diff(np.geomspace(dt_scan, dt_scan + duration, count + 1))
        block = np.tile(blocks[-1][-1], (count, 1))
        block[:, 3] = steps
        block[:, 4] = 0
        blocks.append(block)

    scan_id = 0
    for layer in range(n_layers):
        z = (base_planes + (layer + 1) * layer_planes) * dx
        tracks = list(hatch_tracks(footprint, layer * LAYER_ROTATION_DEG))
        passes = 1 + REMELTS if layer < REMELTED_LAYERS else 1
        for exposure in range(passes):
            for track, (start, end) in enumerate(tracks):
                scan_id += 1
                length = np.linalg.norm(end - start)
                count = int(np.ceil(length / advance))
                xy = start + ((np.arange(count) + 0.5) / count)[:, None] * (end - start)
                block = np.empty((count, 7))
                block[:, :2] = xy
                block[:, 2:] = (
                    z,
                    length / (SPEED_M_S * count),
                    POWER_W,
                    scan_id,
                    layer,
                )
                blocks.append(block)
                if track < len(tracks) - 1:
                    laser_off(TURNAROUND_S)
            if exposure < passes - 1:
                laser_off(REMELT_DELAY_S)
        laser_off(LAYER_COOLDOWN_S)

    # Materialite keeps two trailing path entries beyond the simulated steps.
    padding = np.tile(blocks[-1][-1], (2, 1))
    padding[:, 3] = 0
    x, y, z, dt, power, scan, layer = np.concatenate([*blocks, padding]).T
    laser.dt_step = dt
    laser.import_beam_path(
        x, y, z, np.cumsum(dt), power, scan.astype(int), layer.astype(int)
    )
    return laser


def side_ipf_window(dimensions, base_planes, dx):
    """Select the deposition window centred across the side near the build top."""
    nx, _, nz = dimensions
    width = min(nx, round(800e-6 / dx))
    height = min(nz - base_planes, round(600e-6 / dx))
    left = (nx - width) // 2
    # The first voxel centre lies half a voxel inside the simulated side.
    return (slice(left, left + width), 0, slice(nz - height, nz))


def save_side_ipf(section, orientations, base_planes, dx, output):
    """Plot the same side-plane pixels and mask as the meshing archive."""
    side_spins = section["spin_xz"]
    valid = section["indexed"]
    if not valid.any():
        raise RuntimeError("No resolidified pixels in the side-plane window")

    colors = get_ipf_colors(IPF_DIRECTION, orientations, IPF_SYMMETRY)
    rgb = np.full((*side_spins.shape, 3), 0.9)
    rgb[valid] = colors[side_spins[valid]]
    x, z = section["voxel_corner_origin_m"]
    z -= base_planes * dx
    spacing_x, spacing_z = section["spacing_m"]
    height, width = side_spins.shape
    extent = 1e6 * np.array([x, x + width * spacing_x, z, z + height * spacing_z])
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.imshow(rgb, origin="lower", extent=extent, interpolation="nearest")
    ax.set(
        xlabel="Across side (µm)",
        ylabel="Build direction (µm)",
        title="Wu et al. Fig. 12e · simulated IPF-BD",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"{output} · {valid.mean():.1%} resolidified coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument(
        "--footprint-mm", type=float, nargs=2, default=(1.0, 0.5), metavar=("X", "Y")
    )
    parser.add_argument("--voxel-um", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--no-show", action="store_true", help="Skip the interactive HTML views"
    )
    args = parser.parse_args()

    dx = args.voxel_um * 1e-6
    footprint = np.asarray(args.footprint_mm) * 1e-3
    if (
        args.layers < 1
        or not np.isfinite(dx)
        or dx <= 0
        or not np.isfinite(footprint).all()
        or np.any(footprint < 3 * dx)
    ):
        parser.error(
            "Use a positive layer count and a footprint at least three voxels "
            "wide in both directions"
        )
    layer_planes = round(LAYER_M / dx)
    if layer_planes < 1 or not np.isclose(
        layer_planes * dx, LAYER_M, rtol=0, atol=1e-12
    ):
        parser.error("The voxel size must divide the 20 µm layer thickness")

    xy_planes = np.rint(footprint / dx).astype(int)
    footprint = xy_planes * dx
    base_planes = round(SUBSTRATE_M / dx)
    dims = (*map(int, xy_planes), base_planes + args.layers * layer_planes)
    rng = np.random.default_rng(args.seed)
    spin_count = 10_000
    orientations = Orientation.random(spin_count, rng=rng)
    material = Material(dimensions=dims, spacing=[dx] * 3, origin=[dx / 2] * 3)
    initial_spin = rng.integers(1, spin_count, material.num_points, dtype=np.int32)
    material = material.create_fields(
        {
            "temperature": np.full(material.num_points, INITIAL_TEMPERATURE_K),
            "spin": initial_spin,
        }
    )
    laser = make_scan_path(material, footprint, args.layers, base_planes, layer_planes)
    steps = laser.x_pos.size - 2
    capacity = SPECIFIC_HEAT_J_KG_K * DENSITY_KG_M3
    # Retain Materialite's phase-change model with tungsten latent heats.
    moles_per_m3 = DENSITY_KG_M3 / 0.18384
    model = MeltTrackingModel(
        time_steps=steps,
        progress_bar=True,
        save_history=True,
        save_frequency=steps + 1,
        initial_temperature=INITIAL_TEMPERATURE_K,
        z_range=base_planes + layer_planes,
        seed=args.seed,
        max_spin=spin_count,
        orientations=orientations,
        thermophysical_props={
            "volumetric_specific_heat": capacity,
            "thermal_diffusivity": CONDUCTIVITY_W_M_K / capacity,
            "power_absorptivity": ABSORPTIVITY,
            "melt_temperature": MELT_K,
        },
        enthalpy_props={
            "heat_of_fusion": 35_000 * moles_per_m3,
            "heat_of_vapor": 800_000 * moles_per_m3,
            "vapor_temperature": 5828.0,
            "melt_range": 25.0,
            "vapor_range": 10.0,
        },
    )
    print(
        f"Wu et al. local coupon · {args.layers} layers · "
        f"{dims} voxels · {steps:,} steps",
        flush=True,
    )
    result = model.run(material, laser, "temperature", "spin")
    section = save_simulation_archives(
        result,
        orientations,
        initial_spin,
        model,
        output_dir=args.output.parent,
        deposition_start=base_planes,
        layer_thickness=LAYER_M,
        melt_temperature=MELT_K,
        requested_steps=steps,
        section_window=side_ipf_window(result.dimensions, base_planes, dx),
    )
    save_side_ipf(section, orientations, base_planes, dx, args.output)
    if not args.no_show:
        save_domain_html(result, orientations, args.output.parent)


if __name__ == "__main__":
    main()
