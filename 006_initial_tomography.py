"""
2024/08/02

This script is a static tomographic test to play with the parameters
The differential approach in script 010 runs its own initial tomography

"""
import numpy as np
import matplotlib.pyplot as plt

from tomog.traveltimes import TravelTimes
from tomog.grid import RegularGrid2d
from tomog.tomo_inv import Tomograph


if __name__ == "__main__":

    # ========= Parameters
    # absolute travel times to invert
    traveltime_file = "Timeofflight_at_start.tt.txt"

    # list of paths to exclude from the inversion
    # the absolute travel time of 31-1 is weird
    # the time series of 29-4 is very noisy
    exclude_paths = ["29-4", "31-1", ]  # **please correct**

    # the travel time selected must be saved to disk : use a temporary file
    temporary_travel_time_file = "tmp006_travel_time_selection.tt.npz"

    # set the grid leave some space around the sample
    # all stations must lie within the grid.
    grid = RegularGrid2d(
        xedge_left=-0.005, nx=100, dx=0.0005,
        yedge_bottom=-0.005, ny=120, dy=0.0005,
        )

    # prior velocity model and uncertainty
    prior_velocity = 4800. * np.ones(grid.shape)  # m/s
    prior_uncertainty = 200. * np.ones(grid.shape)  # m/s

    # define the area that must be masked (outside the sample)
    # make sure all stations are inside the sample
    # **please correct using the right shape of the sample**
    masked_area = (grid.yy < -0.001) |\
                    (grid.yy > 0.05) |\
                    (grid.xx < -0.00051) |\
                    (grid.xx > 0.039) |\
                    ((grid.xx >= 0.02) & (grid.yy <= 0.010)) |\
                    ((grid.xx >= 0.02) & (grid.yy >= 0.042))

    # during ray tracing: use this velocity to prevent rays from crossing masked areas
    mask_velocity = 1000.    # m/s

    # option to dipsplay to resolution and posterior uncertainty : difficult to interpret
    compute_resolution = False

    # Inversion parameters
    nknots_x = 5  # number of spline knots in x direction is 2 * nknots_x - 3
    nknots_y = 5  # number of spline knots in y direction is 2 * nknots_y - 3
    max_iter = 20  # max number of iterations
    convergence_threshold = .002  # interruption threshold
    damping = 0.75   # mu_n in Tarantola

    # Export the model to use it as a start point in the differential inversion
    npzout= "out006_initial_tomography.npz"
    pngout = "out006_initial_tomography.png"
    
    # ========= Setup the inversion
    # Write the travel time files including only the paths used during the inversion
    tt = TravelTimes().load(traveltime_file)
    
    # exclude some paths if needed
    if len(exclude_paths):
        for name1_name2 in exclude_paths:
            name1, name2 = name1_name2.split('-')
            assert name1 in tt.source_names or name1 in tt.receiver_names
            assert name2 in tt.source_names or name2 in tt.receiver_names    
            
            tt.delete_rays(
                ((tt.source_names[tt.source_indexs] == name1) & (tt.receiver_names[tt.receiver_indexs] == name2)) |\
                ((tt.source_names[tt.source_indexs] == name2) & (tt.receiver_names[tt.receiver_indexs] == name1)),
                )    
                
    tt.save(temporary_travel_time_file, format="npz")
    del tt  # to avoid confusion

    # build a velocity model based on the grid
    prior_velocity_model = prior_velocity #* np.ones(grid.shape, float)
    prior_uncertainty_model = prior_uncertainty #* np.ones(grid.shape, float)

    tomograph = Tomograph(
        traveltime_file=temporary_travel_time_file,  # travel times and source/receiver coordinates, seconds and meters
        v_prior=prior_velocity_model,  # prior velocity value (homogeneous), in meters per seconds
        v_prior_unc=prior_uncertainty_model,  # uncertainty of v_prior, in meters per seconds
        mask=masked_area,
        mask_velocity=mask_velocity,
        xmin=grid.xedges[0],  # left side of the grid in x direction, in meters
        ymin=grid.yedges[0],  # m
        nx=grid.nx,  # number of samples in fine grid in x direction
        ny=grid.ny,  # number of samples in fine grid in y direction
        dx=grid.dx,  # step of the fine grid in x direction, in meters
        dy=grid.dy,   # step of the fine grid in y direction, in meters
        nknots_x=nknots_x,  # number of spline knots in x direction is 2 * nknots_x - 3
        nknots_y=nknots_y,  # number of spline knots in y direction is 2 * nknots_y - 3
        max_iter=max_iter,  # max number of iterations
        convergence_threshold=convergence_threshold,  # interruption threshold
        damping=damping,   # mu_n in Tarantola
        )

    # ============= Run the inversion
    tomograph.run(compute_resolution=compute_resolution)

    # ============= Export the model
    print(f"saving {npzout}")
    np.savez(npzout,
        # grid parameters
        xedge_left=grid.xedges[0], nx=grid.nx, dx=grid.dx,
        yedge_bottom=grid.yedges[0], ny=grid.ny, dy=grid.dy,
        # velocity model obtained
        mask=tomograph.mask.reshape(grid.shape),    # area to be masked in v_post
        v_post=tomograph.v_post.reshape(grid.shape),  # m/s
        )
    
    # ============= Display
    # ===== Setup the figure
    fig = plt.figure(figsize=(10, 4))

    ax0 = fig.add_subplot(
        121, aspect=1., 
        xlabel="x [m]", ylabel="z [m]", 
        title=f"Solution")
    cax0 = fig.add_axes((0.02, 0.2, 0.008, 0.6))

    ax1 = fig.add_subplot(122, 
        xlabel="#Iteration", ylabel="Cost [a.u.]",
        title="Convergence")

    # ===== Solution subplot
    coll = tomograph.show_v_post(ax0, mode="contourf", cax=cax0)
    tomograph.grid.showgrid(ax0, color="k", alpha=0.05)

    # show the rays computed in the solution model
    tomograph.show_rays(ax0, color="w", alpha=1.0)

    # customize with sources and receivers
    tomograph.show_receivers(ax0, "kv", label="receivers")
    tomograph.show_sources(ax0, "m^", label="sources")
    tomograph.travel_times.show_receivers_names(ax0)
    tomograph.travel_times.show_source_names(ax0)
    ax0.legend(loc=4);

    # =====  Convergence subplot
    tomograph.show_convergence(ax1)
    ax1.grid(True)
    ax1.legend();
    fig.savefig(pngout, bbox_inches="tight", pad_inches=0, dpi=300)

    # ===== 
    if compute_resolution:
        """
        Note:the inversion is run on the Bsplines weights
        This figure shows a projection of the posterior uncertainty and diagonal resolution
        on the grid used to solve the fast marching method
        => resolution values may appear relatively low for this reason
        """
        fig = plt.figure(figsize=(12, 3))
        ax2 = fig.add_subplot(121, aspect=1., xlabel="x [m]", ylabel="z [m]", 
                             title=f"Posterior Uncertainty")
        tomograph.show_v_post_unc(ax2)
        tomograph.show_receivers(ax2, "cv", label="receivers")
        tomograph.show_sources(ax2, "m^", label="sources")
        ax2.legend(loc=2);

        ax3 = fig.add_subplot(122, aspect=1., xlabel="x [m]", ylabel="z [m]", 
                             title=f"Resolution")
        tomograph.show_reso(ax3)#, vmax=1.0)
        tomograph.show_receivers(ax3, "cv", label="receivers")
        tomograph.show_sources(ax3, "w^", label="sources");
        #ax3.legend(loc=2);

    plt.show()
    # Save the plot as PNG (high resolution)
    plt.savefig("my_plot06.png", dpi=300, bbox_inches='tight')

