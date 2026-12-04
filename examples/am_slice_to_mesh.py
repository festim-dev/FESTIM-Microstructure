"""Mesh the full Materialite x-z section in the FESTIM/UPXO environment."""

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / "am_multilayer_wu" / "slice_xz.npz"
OUTPUT = HERE / "results" / "am_slice_to_mesh"
METRES_PER_MICROMETRE = 1e-6


def plot_mesh(mesh, cells, extent_um, output, smoothing_title):
    """Show the full tagged mesh and a detail with triangle edges."""
    from dolfinx.mesh import entities_to_geometry
    from matplotlib.patches import Rectangle
    from matplotlib.tri import Triangulation

    from festim_microstructure.ebsd.plotting import use_agg

    coords_um = mesh.geometry.x[:, :2] / METRES_PER_MICROMETRE
    triangles = entities_to_geometry(mesh, mesh.topology.dim, cells.indices, False)
    triangulation = Triangulation(*coords_um.T, triangles=triangles)
    colors = (cells.values - 1) % 20
    center = (coords_um.min(axis=0) + coords_um.max(axis=0)) / 2
    radius = min(extent_um) / 10

    plt = use_agg()
    fig, (whole, detail) = plt.subplots(1, 2, figsize=(10, 7), layout="constrained")
    for axes, edgecolor, linewidth in ((whole, "none", 0), (detail, "0.25", 0.4)):
        axes.tripcolor(
            triangulation,
            facecolors=colors,
            cmap="tab20",
            vmin=-0.5,
            vmax=19.5,
            edgecolors=edgecolor,
            linewidths=linewidth,
        )
        axes.set_aspect("equal")
        axes.set_xlabel("x (µm)", fontsize=10)
        axes.set_ylabel("z / build direction (µm)", fontsize=10)
        axes.tick_params(labelsize=9)

    whole.set(xlim=(0, extent_um[0]), ylim=(0, extent_um[1]))
    whole.set_title("Full slice", fontsize=12)
    whole.add_patch(Rectangle(center - radius, 2 * radius, 2 * radius, fill=False))
    detail.set(
        xlim=(center[0] - radius, center[0] + radius),
        ylim=(center[1] - radius, center[1] + radius),
    )
    detail.set_title("Triangle detail", fontsize=12)
    fig.suptitle(f"Materialite x-z section · {smoothing_title}", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-slice",
        type=Path,
        default=SOURCE,
        help="Materialite or native EBSD NPZ",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT, help="Mesh output folder"
    )
    parser.add_argument(
        "--smoothing",
        choices=("taubin", "none"),
        default="taubin",
        help="Smooth interior grain boundaries (default) or keep exact pixel edges",
    )
    args = parser.parse_args()
    if not args.source_slice.is_file():
        parser.error(f"Section archive not found: {args.source_slice}")

    from mpi4py import MPI

    from festim_microstructure.ebsd import (
        EbsdMicrostructure,
        UpxoMeshOptions,
        mesh_grains,
    )
    from festim_microstructure.ebsd.archive import read_ebsd
    from festim_microstructure.ebsd.mesh_checks import (
        AreaReportOptions,
        measure,
        write_network_png,
    )
    from festim_microstructure.msh4 import read_mesh

    if MPI.COMM_WORLD.size != 1:
        parser.error("Run this example as a single Python process.")

    archive = args.source_slice.resolve()
    with np.load(archive, allow_pickle=False) as fields:
        if not bool(fields.get("simulation_complete", True)):
            parser.error(f"The section comes from an incomplete simulation: {archive}")
    data = read_ebsd(archive)
    np.testing.assert_array_equal(data.indexed, data.labels > 0)
    rows, columns = np.nonzero(data.indexed)
    print(
        f"Meshing {data.ncells:,} grain pieces over {len(rows):,} pixels from {archive}"
    )
    use_taubin = args.smoothing == "taubin"
    stem = "poly-taubin" if use_taubin else "poly"
    options = UpxoMeshOptions(
        smoothing=args.smoothing,
        smooth_iter=5,
        smooth_lambda=0.25,
        smooth_mu=-0.265,
        thin_grain_px=2.5 if use_taubin else 0.0,
        max_area_change=0.05,
        pin_mask_boundaries=use_taubin,
    )
    base = mesh_grains(
        archive,
        options,
        workdir=args.output,
        stem=stem,
        unit=METRES_PER_MICROMETRE,
        force=False,
    )

    print("Reading the tagged mesh and checking grain orientations and areas")
    mesh, cells, facets = read_mesh(base, gdim=2)
    np.testing.assert_array_equal(
        np.unique(cells.values), np.arange(1, data.ncells + 1)
    )
    coords_m = mesh.geometry.x[:, :2]
    bounds_m = np.stack((coords_m.min(axis=0), coords_m.max(axis=0)))
    pixel_bounds = np.array(
        [[columns.min(), rows.min()], [columns.max() + 1, rows.max() + 1]]
    )
    np.testing.assert_allclose(
        bounds_m,
        pixel_bounds * (np.asarray(data.vox) * METRES_PER_MICROMETRE),
        rtol=0,
        atol=1e-14,
    )
    extent_m = tuple(length * METRES_PER_MICROMETRE for length in data.extent)

    mesh_archive = Path(f"{base}-ebsd.npz")
    np.testing.assert_array_equal(read_ebsd(mesh_archive).labels, data.labels)
    micro = EbsdMicrostructure.from_mesh(base, mesh, cells, facets, extent_m)
    micro.check_orientations()
    np.testing.assert_array_equal(micro.grain_quats, data.grain_quats)
    areas = measure(
        archive,
        f"{base}.msh4",
        AreaReportOptions(
            csv=f"{base}-areachange.csv", mesh_unit=METRES_PER_MICROMETRE
        ),
    )
    np.testing.assert_allclose(
        areas.a_mesh,
        areas.a_raster,
        rtol=options.max_area_change if use_taubin else 1e-8,
        atol=1e-10,
    )

    preview = "mesh-taubin.png" if use_taubin else "mesh.png"
    smoothing_title = "Taubin smoothing" if use_taubin else "Exact pixels"
    plot_mesh(mesh, cells, data.extent, base.parent / preview, smoothing_title)
    write_network_png(base, mesh, micro, mesh_archive)
    print(
        f"Validated {cells.values.size:,} triangles and {micro.n_grains:,} grain "
        f"orientations over {areas.mesh_total:,.0f} µm².\n"
        f"Mesh and diagnostics: {base.parent}"
    )


if __name__ == "__main__":
    main()
