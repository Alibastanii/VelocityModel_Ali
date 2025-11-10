"""
2024/08/02

Preprocess the time series : 
    - load the raw time series csv file with one time series per column
    - eventually : smooth / decimate / exclude paths / force start at dt=0 / ...
    - export the result in a npz file for the next steps : see file out*.npz

"""

import numpy as np
import matplotlib.pyplot as plt


def smooth_irregular(x, y, width):
    """
    Apply a smoothing on a time series that may include holes
    better use on detrend data !!!!
    """
    assert len(x) == len(y)

    yy = np.zeros_like(y)
    yy[1:] = (.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])).cumsum()  # trapeze integration
    xp = x + width / 2.
    xm = x - width / 2.
    yp = np.interp(xp, xp=x, fp=yy)
    ym = np.interp(xm, xp=x, fp=yy)
    w = (yp - ym) / (xp - xm) 

    return w


if __name__ == "__main__":

    # ============== Parameters
    data_file = "Timeshift_p5953_run5.txt"
    smooth_width = 2.  # in time unit : seconds I guess?
    decim_factor = 10000  # take one sample over decim_factor after smoothing
    npzout = f'out000_timeseries_smooth{smooth_width}.npz'

    # names of the columns to exclude like "29_4 (bottom-top)", paths can be excluded later
    exclude_pathnames = ["29_4 (bottom-top)", ]

    # if the time series do not start at dt=0 => force it to 0
    force_start_at_0 = True

    # ============== 
    # read the header line
    with open(data_file, 'r') as fid:
        # first column = time array
        # then one ray parth per column
        pathnames = np.asarray(fid.readline().split('\n')[0].split(','), str)
        
    # load the data array
    data = np.genfromtxt(data_file, delimiter=",", skip_header=1)

    # exclude some ray paths
    for exclude_pathname in exclude_pathnames:
        for n, pathname in enumerate(pathnames):
            if pathname == exclude_pathname:
                print(f'excluding path "{pathname}"')
                pathnames = np.hstack((pathnames[:n], pathnames[n+1:]))
                data = np.concatenate((data[:, :n], data[:, n+1:]), axis=1)
                break
        else:
            raise ValueError(f'{exclude_pathname=} was not found among {pathnames=}')

    # apply temporal smoothing (column 0 is the time vector)
    if smooth_width > 0:
        for i in range(1, data.shape[1]):

            # get time array and one time series
            x, y = data[:, 0], data[:, i]

            # => replace bad data by nan here if needed

            # exclude nan    
            nan = np.isnan(y)
            x = x[~nan]
            y = y[~nan]    
            
            # get the trend for smoothing
            a = (y[-1] - y[0]) / (x[-1] - x[0])
            trend = a * (x - x[0]) + y[0]

            # detrend / smooth / retrend
            ys = smooth_irregular(x, y-trend, width=smooth_width) + trend
          
            # overwrite the data with the smooth version of it
            data[~nan, i] = ys

    # decimate after smoothing
    if decim_factor > 1:
        data = data[::decim_factor]
        
    # eliminate all columns in at least one nan occurs in a given row
    data = data[~np.isnan(data).any(axis=1), :]
    
    # force start at 0
    if force_start_at_0:
        data -= data[0, :]

    # convert microseconds to seconds (the date is assumed in seconds already)
    data[:, 1:] *= 1e-6  

    # export the smooth time series as .npz file
    print(f"saving {npzout=}")
    np.savez(npzout, 
        time_array=data[:, 0],  # 1d array, growing, seconds
        pathnames=pathnames[1:],  # 1d str array with path names
        data_array=data[:, 1:],  # 2d array, rows correspond to dates, in seconds
        smooth_width=smooth_width,  # float, the length of the smoothing window used
        )

