"""
Static Tomographic Inversion - Compatible with TimeShift-based preprocessing
"""

import numpy as np
import matplotlib.pyplot as plt

from tomog.traveltimes import TravelTimes
from tomog.grid import RegularGrid2d
from tomog.tomo_inv import Tomograph

if __name__ == "__main__":

    # ====== Parameters ======
    traveltime_file = "Timeofflight_at_start.tt.txt"  # Custom file from your processing
    exclude_paths = []  # No path exclusions as per your updates

    # Output files
    temporary_travel_time_file = "tmp_travel_time_selected.tt.npz"
    npzout = "initial_velocity_model.npz"
    pngout = "initial_velocity_model.png"

    # ====== Grid Parameters (Same as before) ======
    grid = RegularGrid2d(
        xedge_left=-0.005, nx=100, dx=0.0005,
        yedge_bottom=-0.005, ny=120, dy=0.0005,
    )

    # ====== Prior Model and Mask ======
    prior_velocity = 4800. * np.ones(grid.shape)
    prior_uncertainty = 200. * np.ones(grid.shape)

    masked_area = (grid.yy < -0.001) |\
                  (grid.yy > 0.042) |\
                  (grid.xx < -0.00051) |\
                  (grid.xx > 0.039) |\
                  ((grid.xx >= 0.02) & (grid.yy <= 0.010)) |\
                  ((grid.xx >= 0.02) & (grid.yy >= 0.042))

    mask_velocity = 1000.  # Velocity for masked areas

    # ====== Inversion Settings ======
    nknots_x, nknots_y = 5, 5
    max_iter = 20
    convergence_threshold = 0.002
    damping = 0.75
    compute_resolution = False

    # ====== Prepare Travel Times ======
    tt = TravelTimes().load(traveltime_file)

    # No excluded paths
    for name1_name2 in exclude_paths:
        name1, name2 = name1_name2.split('-')
        assert name1 in tt.source_names or name1 in tt.receiver_names
        assert name2 in tt.source_names or name2 in tt.receiver_names    
        tt.delete_rays(
            ((tt.source_names[tt.source_indexs] == name1) & (tt.receiver_names[tt.receiver_indexs] == name2)) |
            ((tt.source_names[tt.source_indexs] == name2) & (tt.receiver_names[tt.receiver_indexs] == name1))
        )

    tt.save(temporary_travel_time_file, format="npz")

    # ====== Run Tomography ======
    tomograph = Tomograph(
        traveltime_file=temporary_travel_time_file,
        v_prior=prior_velocity,
        v_prior_unc=prior_uncertainty,
        mask=masked_area,
        mask_velocity=mask_velocity,
        xmin=grid.xedges[0], ymin=grid.yedges[0],
        nx=grid.nx, ny=grid.ny, dx=grid.dx, dy=grid.dy,
        nknots_x=nknots_x, nknots_y=nknots_y,
        max_iter=max_iter,
        convergence_threshold=convergence_threshold,
        damping=damping
    )

    tomograph.run(compute_resolution=compute_resolution)

    # ====== Export Results ======
    print(f"Saving results to {npzout}")
    np.savez(npzout,
             xedge_left=grid.xedges[0], nx=grid.nx, dx=grid.dx,
             yedge_bottom=grid.yedges[0], ny=grid.ny, dy=grid.dy,
             mask=tomograph.mask.reshape(grid.shape),
             v_post=tomograph.v_post.reshape(grid.shape))

    # ====== Plotting ======
    fig = plt.figure(figsize=(10, 4))
    ax0 = fig.add_subplot(121, aspect=1., xlabel="x [m]", ylabel="z [m]", title="Velocity Model")
    cax0 = fig.add_axes((0.02, 0.2, 0.008, 0.6))
    ax1 = fig.add_subplot(122, xlabel="#Iteration", ylabel="Cost [a.u.]", title="Convergence")

    coll = tomograph.show_v_post(ax0, mode="contourf", cax=cax0)
    tomograph.grid.showgrid(ax0, color="k", alpha=0.05)
    tomograph.show_rays(ax0, color="w")
    tomograph.show_receivers(ax0, "kv", label="receivers")
    tomograph.show_sources(ax0, "m^", label="sources")
    tomograph.travel_times.show_receivers_names(ax0)
    tomograph.travel_times.show_source_names(ax0)
    ax0.legend(loc=4)

    tomograph.show_convergence(ax1)
    ax1.grid(True)
    ax1.legend()

    fig.tight_layout()
    fig.savefig(pngout, bbox_inches="tight", pad_inches=0, dpi=300)
    plt.savefig("velocity_model_4_updated.png", dpi=300, bbox_inches='tight')
    plt.show()
