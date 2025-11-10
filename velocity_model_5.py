"""
Differential Tomography Script (Fixed for Pathname Mapping)
"""

import matplotlib
matplotlib.use('agg')  # Use non-interactive backend for saving figures
import copy, os
import numpy as np
import matplotlib.pyplot as plt

from tomog.traveltimes import TravelTimes
from tomog.grid import RegularGrid2d, cross_grid_many
from tomog.tomo_inv import Tomograph
from tomog.utils import cccfcmap4, cccfcmap4b


def map_to_pathname(source, receiver):
    """Map source and receiver IDs to R#_T# format used in time series pathnames."""
    return f"R{source}_T{receiver}"


def time_series_to_traveltimes_delays(travel_times_at_start):
    with np.load(timeseries_file) as loader:
        ts_time_array = loader['time_array']
        ts_pathnames = loader['pathnames']
        ts_data_array = loader['data_array']

    for n_time, current_time in enumerate(ts_time_array):
        travel_times_delays = copy.deepcopy(travel_times_at_start)

        source_names = travel_times_delays.source_names[travel_times_delays.source_indexs]
        receiver_names = travel_times_delays.receiver_names[travel_times_delays.receiver_indexs]

        for n_path, (source_name, receiver_name) in enumerate(zip(source_names, receiver_names)):
            mapped_name = map_to_pathname(source_name, receiver_name)
            reverse_name = map_to_pathname(receiver_name, source_name)

            try:
                column_index = np.where(ts_pathnames == mapped_name)[0][0]
            except IndexError:
                try:
                    column_index = np.where(ts_pathnames == reverse_name)[0][0]
                except IndexError:
                    raise ValueError(f"{mapped_name} or {reverse_name} not found in time series pathnames.")

            travel_times_delays.travel_times[n_path] = ts_data_array[n_time, column_index]

        yield n_time, current_time, travel_times_delays


if __name__ == "__main__":
    # ===== Parameters =====
    traveltime_file = "Timeofflight_at_start.tt.txt"
    timeseries_file = "out_timeshift_smooth2.0.npz"
    temporary_travel_time_file = "tmp010_travel_time_selection.tt.npz"

    time_delay_uncertainty = 1.e-7
    regularization_constant = 0.3
    npzout = "out010_initial_tomography.npz"
    pngout_format = "out010_tomodt/{n_time:06d}_T{current_time:.2f}.png"

    # ==== Grid and Mask ====
    grid = RegularGrid2d(xedge_left=-0.005, nx=100, dx=0.0005,
                         yedge_bottom=-0.005, ny=120, dy=0.0005)

    masked_area = (grid.yy < -0.001) | (grid.yy > 0.042) | \
                  (grid.xx < -0.00051) | (grid.xx > 0.039) | \
                  ((grid.xx >= 0.02) & (grid.yy <= 0.010)) | \
                  ((grid.xx >= 0.02) & (grid.yy >= 0.042))

    mask_velocity = 1000.0
    nknots_x = 5
    nknots_y = 5
    relative_variation_range_percents = 8.0
    tomo_cmap = plt.get_cmap('jet_r')
    relative_time_delays_cmap = cccfcmap4b()
    relative_velocity_variations_cmap = cccfcmap4b(reverse=True)
    max_residual_value = 0.1  # µs
    time_residuals_cmap = plt.get_cmap('hot_r')
    prior_velocity = 4800.
    prior_uncertainty = 200.
    start_from_homogeneous_model = False

    # ===== Initial Travel Time Setup =====
    tt = TravelTimes().load(traveltime_file)
    tt.save(temporary_travel_time_file, format="npz")
    del tt

    # ===== Initial Tomography =====
    tomograph = Tomograph(
        traveltime_file=temporary_travel_time_file,
        v_prior=prior_velocity,
        v_prior_unc=prior_uncertainty,
        mask=masked_area,
        mask_velocity=mask_velocity,
        xmin=grid.xedges[0],
        ymin=grid.yedges[0],
        nx=grid.nx, ny=grid.ny,
        dx=grid.dx, dy=grid.dy,
        nknots_x=nknots_x,
        nknots_y=nknots_y,
        max_iter=1 if start_from_homogeneous_model else 20,
        convergence_threshold=0.002,
        damping=0.0 if start_from_homogeneous_model else 0.75,
    )
    tomograph.run(compute_resolution=False)
    tomograph0 = copy.deepcopy(tomograph)

    sigma_dt = time_delay_uncertainty * np.ones_like(tomograph.d_post)
    sigma_dw = regularization_constant * np.ones_like(tomograph.w_post)

    generator = time_series_to_traveltimes_delays(copy.deepcopy(tomograph0.travel_times))

    for n_time, current_time, travel_times_delays in generator:
        if n_time % 100 != 0:
            continue  # Skip unless every 100th frame
        figname = pngout_format.format(n_time=n_time, current_time=current_time)
        os.makedirs(os.path.dirname(figname), exist_ok=True)

        dt_obs = travel_times_delays.travel_times
        cdt_inv = np.diag(sigma_dt ** -2.)
        cdw_inv = np.diag(sigma_dw ** -2.)
        A = tomograph.g_post.T @ cdt_inv @ tomograph.g_post + cdw_inv
        b = tomograph.g_post.T @ cdt_inv @ dt_obs
        dw_inv = np.linalg.solve(A, b)
        dlnv_inv = -tomograph.bsplines @ dw_inv
        dt_calc = tomograph.g_post @ dw_inv

        travel_times_delays.set_rays(tomograph.computer_rays(1. / tomograph.v_post))

        fig = plt.figure(figsize=(20, 4))
        ax_tt_delays = fig.add_subplot(141)
        ax_abs_vel = fig.add_subplot(142, sharex=ax_tt_delays, sharey=ax_tt_delays)
        ax_rel_vel = fig.add_subplot(143, sharex=ax_tt_delays, sharey=ax_tt_delays)
        ax_residuals = fig.add_subplot(144, sharex=ax_tt_delays, sharey=ax_tt_delays)

        for ax in [ax_tt_delays, ax_abs_vel, ax_rel_vel, ax_residuals]:
            ax.set_aspect(1.)

        cax_tt_delays = fig.add_axes((ax_tt_delays.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_abs_vel = fig.add_axes((ax_abs_vel.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_rel_vel = fig.add_axes((ax_rel_vel.get_position().x1 - 0.008, 0.3, 0.004, 0.4))
        cax_residuals = fig.add_axes((ax_residuals.get_position().x1 - 0.008, 0.3, 0.004, 0.4))

        travel_times_delays_displayed = copy.deepcopy(travel_times_delays)
        travel_times_delays_displayed.travel_times = (
            100. * travel_times_delays_displayed.travel_times /
            tomograph0.travel_times.travel_times)

        travel_times_delays_displayed.show(ax_tt_delays, which="time",
                                           vmin=-relative_variation_range_percents,
                                           vmax=relative_variation_range_percents,
                                           cmap=relative_time_delays_cmap,
                                           linewidth=3, alpha=0.8, cax=cax_tt_delays)
        ax_tt_delays.set_title('Relative Time Delays $dt_{ij}(T) / t_{ij}(T_0)$')
        cax_tt_delays.set_ylabel('Relative Time Delays [$ \% $]')
        tomograph.show_rays(ax=ax_tt_delays, color="k", linestyle=":", alpha=0.3)

        coll = tomograph.grid.pcolormesh(ax_abs_vel,
            np.ma.masked_where(tomograph.mask.reshape(tomograph.grid.shape),
                               tomograph.v_post.reshape(tomograph.grid.shape)),
            vmin=prior_velocity * (1. - relative_variation_range_percents/100.),
            vmax=prior_velocity * (1. + relative_variation_range_percents/100.),
            cmap=tomo_cmap)
        plt.colorbar(coll, ax=ax_abs_vel, cax=cax_abs_vel)
        ax_abs_vel.set_title('Updated Velocity and Ray-paths')
        cax_abs_vel.set_ylabel('Velocity [$ m/s $]')

        coll = tomograph.grid.pcolormesh(ax_rel_vel,
            np.ma.masked_where(tomograph.mask.reshape(tomograph.grid.shape),
                               (100. * dlnv_inv).reshape(tomograph.grid.shape)),
            vmin=-relative_variation_range_percents,
            vmax=relative_variation_range_percents,
            cmap=relative_velocity_variations_cmap)
        plt.colorbar(coll, ax=ax_rel_vel, cax=cax_rel_vel)
        ax_rel_vel.set_title('Differential Tomographic Model T vs T0')
        cax_rel_vel.set_ylabel('Relative Velocity Variations [$ \% $]')

        travel_times_delays_residues = copy.deepcopy(travel_times_delays)
        travel_times_delays_residues.travel_times = 1e6 * np.abs(dt_calc - dt_obs)
        travel_times_delays_residues.show(ax_residuals, which="time",
                                          vmin=0., vmax=max_residual_value,
                                          cmap=time_residuals_cmap,
                                          linewidth=3, alpha=0.8,
                                          cax=cax_residuals)
        ax_residuals.set_title('Time Delays Residuals')
        cax_residuals.set_ylabel('Time Delays Residuals [$ \mu s $]')
        tomograph.show_rays(ax=ax_residuals, color="k", linestyle=":", alpha=0.3)

        for ax in [ax_tt_delays, ax_abs_vel, ax_rel_vel, ax_residuals]:
            tomograph.show_receivers(ax, "kv", label="receivers")
            tomograph.show_sources(ax, "m^", label="sources")
            tomograph.travel_times.show_receivers_names(ax, color="k")
            tomograph.travel_times.show_source_names(ax, color="m", ha="right")
            ax.set_xlabel('$x [m]$')
            ax.set_ylabel('$y [m]$')

        tomograph.show_rays(ax=ax_abs_vel, color="k", alpha=0.3)
        fig.suptitle(r'$T=$ %.2f      $T_0$ = 0.00' % current_time)
        print(figname)
        fig.savefig(figname, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

        tomograph.travel_times.travel_times = tomograph0.travel_times.travel_times + dt_obs
        tomograph.w_post = tomograph0.w_post + dw_inv
        s_post = tomograph.k * np.exp(tomograph.bsplines.dot(tomograph.w_post))
        tomograph.v_post = 1. / s_post
        rays = tomograph.computer_rays(slowness_model=s_post)
        x_post = cross_grid_many(grid, rays)
        tomograph.d_post = x_post.dot(s_post)
        tomograph.g_post = x_post.dot(np.diag(s_post)).dot(tomograph.bsplines)
