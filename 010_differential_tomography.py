"""
2024/08/02

This script preforms differential inversion
    - It first run its own initial tomography
        I do not reuse the results of script 006 to make sure that the
        parameters (raypath selection / grid) are consistent between the initial tomography
        and the differential ones
    - The it iterates on the time series preprocessed in script 000

"""

import matplotlib
matplotlib.use('agg')  # backend to skip figures creations
import copy, os

import numpy as np
import matplotlib.pyplot as plt

from tomog.traveltimes import TravelTimes
from tomog.grid import RegularGrid2d, cross_grid_many
from tomog.tomo_inv import Tomograph
from tomog.utils import cccfcmap4, cccfcmap4b


def time_series_to_traveltimes_delays(travel_times_at_start):
    """
    It is convenient to store time delays at each date in an object 
    called "TraveTimes" that was originally meant for static tomography

    This method uses a "template" object (including the absolute travel times at start)
    in which only the required source-receiver paths have been selected

    it replaces the travel times of each ray path by the current time delay at time T

    """

    # load the time series preprocessed in script 000
    with np.load(timeseries_file) as loader:
        ts_time_array = loader['time_array']
        ts_pathnames = loader['pathnames']
        ts_data_array = loader['data_array']  # one column per path

    # loop over the dates (rows in the time delay table)
    for n_time, current_time in enumerate(ts_time_array):
        # if n_time and n_time % 100:
        #     continue
            
        # generate a new travel time object that contains the travel time changes
        # relative to the beginning of the experiment
        
        # copy the travel time object with the absolute times of flight
        travel_times_delays = copy.deepcopy(travel_times_at_start)

        # get all the paths that have been retained
        source_names = travel_times_delays.source_names[travel_times_delays.source_indexs]
        receiver_names = travel_times_delays.receiver_names[travel_times_delays.receiver_indexs]        
        
        # loop over source-receiver paths
        for n_path, (source_name, receiver_name) in enumerate(zip(source_names, receiver_names)):
        
            # search for the right column to read 
            search = np.array([f"{source_name}_{receiver_name}" in ts_pathname for ts_pathname in ts_pathnames], bool)
            search |= np.array([f"{receiver_name}_{source_name}" in ts_pathname for ts_pathname in ts_pathnames], bool)            
            
            if search.sum() == 1:
                # search the column of the data file that corresponds to this path
                column_index = np.arange(ts_pathnames.size)[search][0]
                
                # set the time delay into the travel time object
                # print(ts_data_array[n_time, column_index])
                travel_times_delays.travel_times[n_path] = ts_data_array[n_time, column_index]
                
            elif search.sum() > 1:
                raise ValueError(                
                    f'path {source_name}-{receiver_name} '
                    f'might correspond to several entries among {ts_pathnames}, please check')                             
                    
            elif search.sum() == 0:
                raise ValueError(
                    f'path {source_name}-{receiver_name} '
                    f'not found among {ts_pathnames}, please check')             
            else:
                raise
        # print('********************************', travel_times_delays.travel_times)
        yield n_time, current_time, travel_times_delays


if __name__ == "__main__":

    # ===================================
    # ========= Parameters

    # ==== Input data files
    # Absolute travel times at start
    traveltime_file = "Timeofflight_at_start.tt.txt"

    # Time delay time series as processed by script 000_preprocess_time_series
    timeseries_file = "./out000_timeseries_smooth2.0.npz"

    # Presumed uncertainty of travel time delays in sec, could be estimated from the data
    # and for each ray path individually
    time_delay_uncertainty = 1.e-7

    # arbitrary weight, low value means regularize the dv/v more severely
    regularization_constant = 0.3

    # ==== Paths to use in the initial tomography and monitoring
    # list of paths to exclude from the inversion
    # note : if a path has been excluded from the time series in 000,
    # then it must be excluded here also
    #exclude_paths = ["31-1", "29-4",]   # **please correct**

    # the travel time selected must be saved to disk : use a temporary file
    temporary_travel_time_file = "tmp010_travel_time_selection.tt.npz"

    # ==== Grid
    # set the grid leave some space around the sample
    # all stations must lie within the grid.
    grid = RegularGrid2d(
        xedge_left=-0.005, nx=100, dx=0.0005,
        yedge_bottom=-0.005, ny=120, dy=0.0005,
        )

    # ==== Initial tomography
    # prior velocity model and uncertainty
    # these values are used in the initial tomography
    prior_velocity = 4800.  # m/s, homogeneous
    prior_uncertainty = 200.  # m/s, homogeneous
    # use the flag nelow to start the monitoring from a homogeneous model at prior_velocity
    start_from_homogeneous_model = False

    # define the area that must be masked (outside the sample)
    # make sure all stations are inside the sample
    # **please correct using the right shape of the sample**
    masked_area = (grid.yy < -0.001) |\
                    (grid.yy > 0.042) |\
                    (grid.xx < -0.00051) |\
                    (grid.xx > 0.039) |\
                    ((grid.xx >= 0.02) & (grid.yy <= 0.010)) |\
                    ((grid.xx >= 0.02) & (grid.yy >= 0.042))

    # during ray tracing: use this velocity to prevent rays from crossing masked areas
    mask_velocity = 1000.    # m/s

    # Inversion parameters
    nknots_x = 5  # number of spline knots in x direction is 2 * nknots_x - 3
    nknots_y = 5  # number of spline knots in y direction is 2 * nknots_y - 3

    # Display parameters
    relative_variation_range_percents = 8.0  # in %
    tomo_cmap = plt.get_cmap('jet_r')  # cccfcmap4(reverse=True)  #
    relative_time_delays_cmap = cccfcmap4b()  #
    relative_velocity_variations_cmap = cccfcmap4b(reverse=True)  #

    max_residual_value = 0.1  # microseconds
    time_residuals_cmap = plt.get_cmap('hot_r')

    # Export the model to use it as a start point in the differential inversion
    npzout= "out010_initial_tomography.npz"
    pngout_format = "out010_tomodt/{n_time:06d}_T{current_time:.2f}.png"

    # ===================================
    # ========= Path selection
    # write the travel time files including only the paths to be used in the inversion
    tt = TravelTimes().load(traveltime_file)
    
    # exclude some paths if needed
    if len(exclude_paths):
        for name1_name2 in exclude_paths:
            name1, name2 = name1_name2.split('-')
            assert name1 in tt.source_names or name1 in tt.receiver_names
            assert name2 in tt.source_names or name2 in tt.receiver_names    
            
            tt.delete_rays(
                ((tt.source_names[tt.source_indexs] == name1) &
                 (tt.receiver_names[tt.receiver_indexs] == name2)) |
                ((tt.source_names[tt.source_indexs] == name2) &
                 (tt.receiver_names[tt.receiver_indexs] == name1)),
                )    
                
    tt.save(temporary_travel_time_file, format="npz")
    del tt  # to avoid confusion

    # ===================================
    # ========= Initial tomography
    tomograph = Tomograph(
        traveltime_file=temporary_travel_time_file,  # travel times and source/receiver coordinates, seconds and meters
        v_prior=prior_velocity,  # prior velocity value (homogeneous=>float), in meters per seconds
        v_prior_unc=prior_uncertainty,  # uncertainty of v_prior, in meters per seconds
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
        max_iter=1 if start_from_homogeneous_model else 20,  # max number of iterations
        convergence_threshold=0.002,  # interruption threshold
        damping=0.0 if start_from_homogeneous_model else 0.75,   # mu_n in Tarantola
        )

    # if start_from_homogeneous_model is False, this run remains
    # necessary to initiate the internal variables "_post" in tomograph
    tomograph.run(compute_resolution=False)   
    tomograph0 = copy.deepcopy(tomograph)

    # =================================
    # ========= Differential tomography

    # Presumed uncertainty of the time delays
    sigma_dt = time_delay_uncertainty * np.ones_like(tomograph.d_post)
    # Regularization of the bspline weights, ajusted arbitrarily
    sigma_dw = regularization_constant * np.ones_like(tomograph.w_post)

    # store time delays in "TravelTimes" objects at each date
    # The absolute traveltimes are used as a template with only the selected paths
    generator = time_series_to_traveltimes_delays(copy.deepcopy(tomograph0.travel_times))

    # loop over dates
    for n_time, current_time, travel_times_delays in generator:

        n_time: int  # index of the time considered
        current_time: float  # current date in seconds
        travel_times_delays: TravelTimes  # time delays measured for each path at this date, in seconds

        # name of the figure to create
        figname = pngout_format.format(n_time=n_time, current_time=current_time)
        
        # if os.path.isfile(figname):
        #     # the figure exists already
        #     print(f'skip {figname}')
        #     continue
        os.makedirs(os.path.dirname(figname), exist_ok=True)

        # Warning the delays used are relative to the beginning of the experiment
        # not cumultaive. The Frechet derivatives are computed in the current model
        dt_obs = travel_times_delays.travel_times

        cdt_inv = np.diag(sigma_dt ** -2.)  # inverse convariance matrix
        cdw_inv = np.diag(sigma_dw ** -2.)  # inverse convariance matrix

        # inversion system
        A = tomograph.g_post.T.dot(cdt_inv).dot(tomograph.g_post) + cdw_inv
        b = tomograph.g_post.T.dot(cdt_inv).dot(dt_obs)

        # solve the inverse problem
        dw_inv = 0. + np.linalg.solve(A, b)

        # convert bsplines weights variations intto relative velcity variations
        dlnv_inv = -tomograph.bsplines.dot(dw_inv)

        # compute the predicted travel time delays in the inverted model
        dt_calc = tomograph.g_post.dot(dw_inv)

        # ============== Display

        # Trick: attach the current ray paths to the travel_times_delays object
        # to display the colored paths (relative time delays and residuals)
        # along the true ray trajectory and not straight lines
        travel_times_delays.set_rays(
            tomograph.computer_rays(1./tomograph.v_post))
        
        # ====== create the figure and axes
        fig = plt.figure(figsize=(20, 4))

        # axes for the main subplots
        ax_tt_delays = fig.add_subplot(141)
        ax_abs_vel   = fig.add_subplot(142, sharex=ax_tt_delays, sharey=ax_tt_delays)
        ax_rel_vel   = fig.add_subplot(143, sharex=ax_tt_delays, sharey=ax_tt_delays)
        ax_residuals = fig.add_subplot(144, sharex=ax_tt_delays, sharey=ax_tt_delays)

        for ax in [ax_tt_delays, ax_abs_vel, ax_rel_vel, ax_residuals]:
            ax.set_aspect(1.)

        # axes for colorbars
        cax_tt_delays = fig.add_axes((ax_tt_delays.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_abs_vel   = fig.add_axes((ax_abs_vel.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_rel_vel   = fig.add_axes((ax_rel_vel.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_residuals = fig.add_axes((ax_residuals.get_position().x1 - 0.008, 0.3, 0.004, 0.4))

        # ============== Current time delays (reltative to the start time)
        travel_times_delays_displayed = copy.deepcopy(travel_times_delays)

        # convert time delays to relative time delays in % for display only
        travel_times_delays_displayed.travel_times = (
                100. * travel_times_delays_displayed.travel_times / tomograph0.travel_times.travel_times)

        # display the input data as colored ray paths
        travel_times_delays_displayed.show(
            ax_tt_delays,
            which="time",  # trick, these are actualy relative times * 100
            vmin=-relative_variation_range_percents, 
            vmax=relative_variation_range_percents, 
            cmap=relative_time_delays_cmap,
            linewidth=3, alpha=0.8, cax=cax_tt_delays)
        ax_tt_delays.set_title('Relative Time Delays $dt_{ij}(T) / t_{ij}(T_0)$')
        cax_tt_delays.set_ylabel('Relative Time Delays [$ \% $]')
        tomograph.show_rays(ax=ax_tt_delays, color="k", linestyle=":", alpha=0.3)
        
        # ============== Absolute velocity model before update
        coll = tomograph.grid.pcolormesh(
            ax_abs_vel,
            np.ma.masked_where(
                tomograph.mask.reshape(tomograph.grid.shape),
                tomograph.v_post.reshape(tomograph.grid.shape),
                ),
            vmin=prior_velocity * (1. - relative_variation_range_percents/100.),
            vmax=prior_velocity * (1. + relative_variation_range_percents/100.),
            cmap=tomo_cmap,
            )
        plt.colorbar(coll, ax=ax_abs_vel, cax=cax_abs_vel)
        ax_abs_vel.set_title('Updated Velocity and Ray-paths')
        cax_abs_vel.set_ylabel('Velocity [$ m/s $]')

        # ============== Velocity perturbations relative to the initial model
        coll = tomograph.grid.pcolormesh(
            ax_rel_vel,
            np.ma.masked_where(
                tomograph.mask.reshape(tomograph.grid.shape),
                (100. * dlnv_inv).reshape(tomograph.grid.shape),
                ),
            vmin=-relative_variation_range_percents,
            vmax=relative_variation_range_percents,
            cmap=relative_velocity_variations_cmap,
            )
        plt.colorbar(coll, ax=ax_rel_vel, cax=cax_rel_vel, )
        ax_rel_vel.set_title('Differential Tomgraphic Model T vs T0')
        cax_rel_vel.set_ylabel('Relative Velocity Variations [$ \% $]')
        
        # ============== Time delay residuals
        travel_times_delays_residues = copy.deepcopy(travel_times_delays)

        # convert time delays to relative time delays
        travel_times_delays_residues.travel_times = (
                1e6 * np.abs(dt_calc - dt_obs))  # micro seconds
        travel_times_delays_residues.show(
            ax_residuals, which="time",
            vmin=0., 
            vmax=max_residual_value,  # in microsec = delay max observe
            cmap=time_residuals_cmap,
            linewidth=3, alpha=0.8, 
            cax=cax_residuals)
        ax_residuals.set_title('Time Delays Residuals')
        cax_residuals.set_ylabel('Time Delays Residuals [$ \mu s $]')
        tomograph.show_rays(ax=ax_residuals, color="k", linestyle=":", alpha=0.3)
        
        # ==============
        for ax in [ax_tt_delays, ax_abs_vel, ax_rel_vel, ax_residuals]:
            tomograph.show_receivers(ax, "kv", label="receivers")
            tomograph.show_sources(ax, "m^", label="sources")
            tomograph.travel_times.show_receivers_names(ax, color="k")
            tomograph.travel_times.show_source_names(ax, color="m", ha="right")
            ax.set_xlabel('$x [m]$')
            ax.set_ylabel('$y [m]$')
        tomograph.show_rays(ax=ax_abs_vel, color="k", alpha=0.3)

        # ============== Save the figure Here
        T0 = "0."   # might be a true date
        T = f"{current_time:.2f}"  # also
        fig.suptitle(r'$T=$ %s      $T_0$ = %s ' % (T, T0))
        print(figname)
        fig.savefig(figname, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

        # ========================================
        # ========= Update the current state for the next iteration
        # ========================================

        # Update the absolute travel times in tomograph.travel_times
        tomograph.travel_times.travel_times = (
                tomograph0.travel_times.travel_times + dt_obs)

        # The update must be done from the starting model
        # as we invert time delays relative to origin

        tomograph.w_post = tomograph0.w_post + dw_inv
        s_post = tomograph.k * np.exp(+tomograph.bsplines.dot(tomograph.w_post))
        tomograph.v_post = 1. / s_post

        # compute the rays in the updated model
        rays = tomograph.computer_rays(slowness_model=s_post)
        x_post = cross_grid_many(grid, rays)
        tomograph.d_post = x_post.dot(s_post)

        # Frechet derivatives in the updated model
        tomograph.g_post = x_post.dot(np.diag(s_post)).dot(tomograph.bsplines)

