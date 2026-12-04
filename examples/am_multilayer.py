"""Simulate the single-track tungsten wall in Chen et al. (2023), Fig. 13b.

Run in the FESTIM-Microstructure environment with Materialite and CUDA:
    python examples/am_multilayer.py

The default ten-layer run writes a build-direction IPF map of the central
x-z section and exports interactive spin and IPF views of the full domain.
The voxel fields and central section are saved as volume.npz and slice_xz.npz.
Press Q in each PyVista window to save its current view. The model uses a
local scan window and a synthetic substrate.
https://doi.org/10.1016/j.matdes.2023.112363
"""

import argparse
from pathlib import Path

import cupy as cp
import matplotlib as mpl
import numpy as np
import pyvista as pv
from am_slice import make_section
from materialite import Material, get_ipf, get_ipf_colors
from materialite.get_ipf_colors import (
    _get_ipf_colors_from_fundamental_points,
    _get_stereographic_projection,
)
from materialite.models.convolution_microstructure_model import (
    ConvolutionMicrostructureGPUModel,
    LaserBeam,
)
from materialite.tensor import Orientation
from matplotlib import pyplot as plt

mpl.use("Agg")

OUTPUT = Path(__file__).resolve().parent / "results" / "am_multilayer" / "ipf_bd.png"
IPF_DIRECTION = [0, 0, 1]
IPF_SYMMETRY = "bcc"
ANNOTATION_COLOR = "#273748"

# Chen et al., Section 2.1 and Table 1.
REFERENCE_LAYERS = 10  # Number of deposited layers.
LASER_POWER_W = 300.0  # Laser power (W).
SCAN_SPEED_M_S = 0.4  # Laser scan speed (m/s).
LAYER_THICKNESS_M = 25e-6  # Deposited layer thickness (m).
BEAM_SPOT_DIAMETER_M = 100e-6  # Laser spot diameter (m).

# Local model dimensions and scan timing.
ACTIVE_DEPTH_M = 300e-6  # Depth of the moving thermal window (m).
LAYER_DWELL_S = 1e-3  # Assumed laser-off return and layer change (s).
COOLING_TAIL_S = 2e-3  # Cooldown after the last scan (s).
BEAM_DEPTH_M = 30e-6  # Vertical Gaussian heat-source radius (m).

# Chen et al., Section 2.3 and Table 2. Use their 3000 K solid properties
# and apply the FE powder absorptivity as an effective heat-input factor.
INITIAL_TEMPERATURE_K = 295.15  # Initial material temperature (K).
CONDUCTIVITY_W_M_K = 85.0  # Thermal conductivity (W/(m K)).
SPECIFIC_HEAT_J_KG_K = 195.0  # Specific heat capacity (J/(kg K)).
ABSORPTIVITY = 0.68  # Effective absorbed-power fraction (unitless).

# NASA Space Nuclear Propulsion Material Property Handbook, Section 3.2.1.
# https://ntrs.nasa.gov/api/citations/20240004217/downloads/SNP-HDBK-0008_SNP-Material-Handbook.pdf
DENSITY_KG_M3 = 19_250.0  # Tungsten mass density (kg/m³).
MOLAR_MASS_KG_MOL = 0.18384  # Tungsten molar mass (kg/mol).
MELT_TEMPERATURE_K = 3695.0  # Tungsten melting temperature (K).
BOILING_TEMPERATURE_K = 5828.0  # Tungsten boiling temperature (K).
HEAT_OF_FUSION_J_MOL = 35_000.0  # Molar latent heat of fusion (J/mol).
HEAT_OF_VAPOR_J_MOL = 800_000.0  # Molar latent heat of vaporization (J/mol).


class MeltTrackingModel(ConvolutionMicrostructureGPUModel):
    """Record which voxels reached the melting temperature."""

    def _save_fields(self):
        melted = self._temperature.original_set >= self.melt_temperature
        if self.time_step == 0:
            self.ever_melted = melted
        else:
            self.ever_melted |= melted
        super()._save_fields()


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
    travel_time = laser.y_voxels * laser.dx / laser.laser_velocity
    scan_steps = int(np.ceil(travel_time / laser.dt))
    scan_dt = travel_time / scan_steps
    y_start = material.origin[1] - material.spacing[1] / 2
    y_scan = y_start + (np.arange(scan_steps) + 0.5) * scan_dt * laser.laser_velocity
    dwell_steps = int(np.ceil(LAYER_DWELL_S / laser.minimum_time_step))
    cooling_steps = int(np.ceil(COOLING_TAIL_S / laser.minimum_time_step))

    # The solver starts at dt=0 and reserves two trailing path entries.
    y = [np.array([y_start])]
    z = [np.array([z_start_voxels * laser.dx])]
    layer = [np.zeros(1, dtype=int)]
    power = [np.zeros(1)]
    dt = [np.zeros(1)]
    for i in range(n_layers):
        off_steps = cooling_steps + 2 if i == n_layers - 1 else dwell_steps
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


def save_wall_ipf(section, orientations, dx, layers, output):
    """Plot the central section above the substrate, coloured by build direction."""
    start = int(section["deposition_start_index"])
    spin = section["spin_xz"][start:]
    indexed = section["indexed"][start:]
    if not indexed.any():
        raise RuntimeError("The central section contains no resolidified wall pixels")

    colors = get_ipf_colors(IPF_DIRECTION, orientations, IPF_SYMMETRY)
    rgb = np.full((*spin.shape, 3), 0.85)
    rgb[indexed] = colors[spin[indexed]]
    dx_um = dx * 1e6
    height, width = spin.shape
    columns = np.flatnonzero(indexed.any(axis=0))

    fig, ax = plt.subplots(figsize=(4, 6), layout="constrained")
    ax.imshow(
        rgb,
        origin="lower",
        extent=(0, width * dx_um, 0, height * dx_um),
        interpolation="nearest",
    )
    ax.set_xlim(max(0, columns[0] - 4) * dx_um, min(width, columns[-1] + 5) * dx_um)
    ax.set(
        xlabel="Transverse distance x (µm)",
        ylabel="Height above substrate (µm)",
        title=f"Chen et al. Fig. 13b · simulated IPF-BD\n{layers} layers",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, format="png")
    plt.close(fig)


# Adapted from NASA Materialite's TESTING/am-microstructure-example-test.py.
def _add_domain_grid(plotter, grid):
    lengths = np.diff(np.asarray(grid.bounds).reshape(3, 2), axis=1).ravel()
    plotter.show_grid(
        mesh=grid,
        xtitle=f"X ({lengths[0]:g} µm)",
        ytitle=f"Y ({lengths[1]:g} µm)",
        ztitle=f"Z ({lengths[2]:g} µm)",
        n_xlabels=5,
        n_ylabels=3,
        n_zlabels=3,
        fmt="%.0f",
        font_size=12,
        location="outer",
        color=ANNOTATION_COLOR,
    )


def _add_ipf_key(plotter):
    # Sample crystal poles in the cubic fundamental region 0 <= y <= x <= z.
    samples = np.linspace(0, 1, 41)
    x, y = np.meshgrid(samples, samples)
    inside = y <= x
    poles = np.column_stack((x[inside], y[inside], np.ones(inside.sum())))
    points = _get_stereographic_projection(poles)
    cloud = pv.PolyData(np.column_stack((points, np.zeros(len(points)))))
    cloud.point_data["rgb"] = _get_ipf_colors_from_fundamental_points(
        poles, IPF_SYMMETRY
    )

    # Meshes and geometric text are serialized into the browser scene.
    plotter.add_mesh(cloud.delaunay_2d(), scalars="rgb", rgb=True, lighting=False)
    _, boundary = get_ipf(IPF_DIRECTION, Orientation.identity(), IPF_SYMMETRY)
    outline = pv.lines_from_points(
        np.column_stack((boundary, np.full(len(boundary), 0.001)))
    )
    plotter.add_mesh(outline, color=ANNOTATION_COLOR, lighting=False)

    labels = (
        ("BCC IPF-Z", (0.21, 0.445, 0), 0.039),
        ("[001]", (0.015, -0.04, 0), 0.030),
        ("[101]", (0.395, -0.04, 0), 0.030),
        ("[111]", (0.275, 0.312, 0), 0.030),
    )
    for label, center, height in labels:
        glyphs = pv.Text3D(label, center=center, height=height, depth=0)
        plotter.add_mesh(glyphs, color=ANNOTATION_COLOR, lighting=False)

    plotter.view_xy()
    plotter.disable()


def _save_scene(plotter, path):
    if hasattr(plotter, "trame"):
        plotter.trame.export_html(path)
    else:
        plotter.export_html(path)
    print(f"Saved {path}")


def save_domain_html(material, orientations, output_dir):
    """Render and export the full simulation domain as spin and IPF scenes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # VTK numbers cells with x varying fastest. Plot in domain-relative microns.
    fields = material.get_fields().sort_values(["z", "y", "x"])
    grid = pv.ImageData(
        dimensions=material.dimensions + 1,
        spacing=material.spacing * 1e6,
    )
    grid.cell_data["spin"] = fields["spin"].to_numpy(dtype=np.int32)

    plotter = pv.Plotter(notebook=False, window_size=(1200, 650))
    plotter.add_mesh(grid, scalars="spin", cmap="coolwarm", lighting=True)
    _add_domain_grid(plotter, grid)
    plotter.show(
        before_close_callback=lambda scene: _save_scene(scene, output_dir / "spin.html")
    )

    colors = get_ipf_colors(IPF_DIRECTION, orientations, IPF_SYMMETRY)
    colors[0] = 0
    grid.cell_data["ipf_color"] = colors[grid.cell_data["spin"]]
    plotter = pv.Plotter(
        notebook=False,
        shape=(1, 2),
        col_weights=(4, 1),
        border=False,
        window_size=(1200, 650),
    )
    plotter.add_mesh(grid, scalars="ipf_color", rgb=True, lighting=True)
    _add_domain_grid(plotter, grid)
    plotter.subplot(0, 1)
    _add_ipf_key(plotter)
    plotter.subplot(0, 0)
    plotter.show(
        before_close_callback=lambda scene: _save_scene(scene, output_dir / "ipf.html")
    )


def save_simulation_archives(
    material,
    orientations,
    initial_spin,
    model,
    *,
    output_dir,
    deposition_start,
    layer_thickness,
    melt_temperature,
    requested_steps,
    section_window=None,
):
    """Save the final voxel fields and the x-z section for meshing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dims = material.dimensions
    spin = material.extract("spin").astype(np.int32).reshape(dims)
    temperature = material.extract("temperature").reshape(dims)
    melted = cp.asnumpy(model.ever_melted)
    initial = initial_spin.reshape(dims)
    rotations = orientations.rotation_matrix
    spacing, origin = material.spacing, material.origin
    metadata = {
        "layer_thickness_m": layer_thickness,
        "melt_temperature_K": melt_temperature,
        "completed_steps": model.time_step,
        "requested_steps": requested_steps,
    }
    np.savez_compressed(
        output_dir / "volume.npz",
        version=1,
        spin_xyz=spin,
        temperature_K_xyz=temperature,
        ever_melted_xyz=melted,
        initial_spin_xyz=initial,
        spacing_m=spacing,
        voxel_centre_origin_m=origin,
        rotation_matrix_by_spin=rotations,
        bunge_euler_rad_by_spin=orientations.euler_angles,
        deposition_start_index=deposition_start,
        complete=True,
        array_axes="xyz; origin is the centre of voxel [0,0,0]",
        **metadata,
    )
    section = make_section(
        spin,
        temperature,
        melted,
        initial,
        rotations,
        spacing,
        origin,
        deposition_start,
        melt_temperature,
        allow_empty=True,
        window=section_window,
    )
    np.savez_compressed(
        output_dir / "slice_xz.npz", **section, simulation_complete=True, **metadata
    )
    return section


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=REFERENCE_LAYERS)
    parser.add_argument(
        "--footprint", type=int, default=100, help="Voxels in both x and y"
    )
    parser.add_argument(
        "--x-voxels", type=int, help="Override the transverse voxel count"
    )
    parser.add_argument(
        "--y-voxels", type=int, help="Override the scan-direction voxel count"
    )
    parser.add_argument("--voxels-per-layer", type=int, default=5)
    parser.add_argument(
        "--z-start-voxels",
        type=int,
        default=40,
        help="Base and first layer height in voxels",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output PNG path")
    parser.add_argument(
        "--no-show", action="store_true", help="Skip the interactive HTML views"
    )
    args = parser.parse_args()
    if args.output.is_dir():
        parser.error("Pass a file path to --output, such as results/ipf_bd.png")

    nx = args.footprint if args.x_voxels is None else args.x_voxels
    ny = args.footprint if args.y_voxels is None else args.y_voxels
    layer_voxels = args.voxels_per_layer
    base_voxels = args.z_start_voxels - layer_voxels
    if min(nx, ny) < 3 or args.layers < 1 or layer_voxels < 1 or base_voxels < 1:
        parser.error(
            "Use positive layer and base sizes and at least three voxels in x and y"
        )

    dx = LAYER_THICKNESS_M / layer_voxels
    dims = (nx, ny, base_voxels + args.layers * layer_voxels)
    rng = np.random.default_rng(args.seed)
    spin_count = 10_000
    material = Material(dimensions=dims, spacing=[dx] * 3, origin=[dx / 2] * 3)
    initial_spin = rng.integers(1, spin_count, material.num_points, dtype=np.int32)
    material = material.create_fields(
        {
            "temperature": np.full(material.num_points, INITIAL_TEMPERATURE_K),
            "spin": initial_spin,
        }
    )
    orientations = Orientation.random(spin_count, rng=rng)
    orientations[0] = Orientation.identity()
    laser = make_wall_path(material, args.layers, args.z_start_voxels)
    steps = laser.x_pos.size - 2
    capacity = SPECIFIC_HEAT_J_KG_K * DENSITY_KG_M3
    moles_per_m3 = DENSITY_KG_M3 / MOLAR_MASS_KG_MOL
    model = MeltTrackingModel(
        time_steps=steps,
        progress_bar=True,
        save_history=True,
        save_frequency=steps + 1,
        initial_temperature=INITIAL_TEMPERATURE_K,
        z_range=round(ACTIVE_DEPTH_M / dx),
        seed=args.seed,
        max_spin=spin_count,
        orientations=orientations,
        adjust_xy_radii_multiple=3,
        thermophysical_props={
            "thermal_diffusivity": CONDUCTIVITY_W_M_K / capacity,
            "volumetric_specific_heat": capacity,
            "power_absorptivity": ABSORPTIVITY,
            "melt_temperature": MELT_TEMPERATURE_K,
        },
        enthalpy_props={
            "vapor_temperature": BOILING_TEMPERATURE_K,
            "heat_of_fusion": HEAT_OF_FUSION_J_MOL * moles_per_m3,
            "heat_of_vapor": HEAT_OF_VAPOR_J_MOL * moles_per_m3,
            "melt_range": 25.0,  # Materialite phase-change intervals (K).
            "vapor_range": 10.0,
        },
    )
    result = model.run(material, laser, "temperature", "spin")
    section = save_simulation_archives(
        result,
        orientations,
        initial_spin,
        model,
        output_dir=args.output.parent,
        deposition_start=base_voxels,
        layer_thickness=LAYER_THICKNESS_M,
        melt_temperature=MELT_TEMPERATURE_K,
        requested_steps=steps,
    )
    save_wall_ipf(section, orientations, dx, args.layers, args.output)
    print(args.output)
    if not args.no_show:
        save_domain_html(result, orientations, args.output.parent)


if __name__ == "__main__":
    main()
