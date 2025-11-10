import numpy as np

def smooth_irregular(x, y, width):
    """Smooth irregular time series using trapezoidal integration."""
    assert len(x) == len(y)

    yy = np.zeros_like(y)
    yy[1:] = (.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])).cumsum()  # trapezoidal integration
    xp = x + width / 2.
    xm = x - width / 2.
    yp = np.interp(xp, xp=x, fp=yy)
    ym = np.interp(xm, xp=x, fp=yy)
    w = (yp - ym) / (xp - xm)
    return w

if __name__ == "__main__":

    # ====== Parameters ======
    data_file = "TimeShift_flat.txt"   # <--- change to your filename
    smooth_width = 2.0           # seconds
    decim_factor = 1             # no decimation
    npzout = f'out_timeshift_smooth{smooth_width}.npz'
    force_start_at_0 = True      # shift first sample to 0

    # ====== Load Numeric Data (No Header) ======
    data = np.loadtxt(data_file, delimiter=",")  # pure numeric file

    # Columns: 0-8 time shifts (µs), 9 time vector (s)
    time_shifts = data[:, 0:9]
    time_vector = data[:, 9]

    # Pathnames manually defined
    pathnames = np.array([
        "R1_T1", "R2_T1", "R3_T1",
        "R1_T2", "R2_T2", "R3_T2",
        "R1_T3", "R2_T3", "R3_T3"
    ])

    # ====== Smoothing ======
    for i in range(time_shifts.shape[1]):
        x = time_vector
        y = time_shifts[:, i]

        nan = np.isnan(y)
        x_valid = x[~nan]
        y_valid = y[~nan]

        # Linear trend removal
        a = (y_valid[-1] - y_valid[0]) / (x_valid[-1] - x_valid[0])
        trend = a * (x_valid - x_valid[0]) + y_valid[0]

        # Smooth and retrend
        ys = smooth_irregular(x_valid, y_valid - trend, width=smooth_width) + trend

        # Replace smoothed values
        time_shifts[~nan, i] = ys

    # ====== Optional: Force Start at 0 ======
    if force_start_at_0:
        time_shifts -= time_shifts[0, :]
        time_vector -= time_vector[0]

    # Convert µs → s
    time_shifts *= 1e-6

    # Remove any row with NaN
    valid_rows = ~np.isnan(time_shifts).any(axis=1)
    time_shifts = time_shifts[valid_rows, :]
    time_vector = time_vector[valid_rows]

    # Decimation
    if decim_factor > 1:
        time_shifts = time_shifts[::decim_factor, :]
        time_vector = time_vector[::decim_factor]

    # ====== Save Processed Data ======
    np.savez(npzout,
             time_array=time_vector,
             pathnames=pathnames,
             data_array=time_shifts,
             smooth_width=smooth_width)

    print(f"Processing complete! Saved to {npzout}")
