"""
Quality control : check the result of preprocessing
"""

import numpy as np
import matplotlib.pyplot as plt

# Input NPZ file from first script
npzin = 'out_timeshift_smooth2.0.npz'  # <-- match the first script output

with np.load(npzin, 'r') as loader:
    time_array = loader['time_array']
    data_array = loader['data_array']
    pathnames = loader['pathnames']

    plt.figure(figsize=(12, 6))
    for n, pathname in enumerate(pathnames):
        hdl, = plt.plot(time_array, data_array[:, n], label=pathname)
        # label at last point
        plt.text(time_array[-1], data_array[-1, n], pathname,
                 color=hdl.get_color(), fontsize=8)

    plt.xlabel("Time (s)")
    plt.ylabel("Time Shift (s)")
    plt.title("Smoothed Time Shifts for All Tx-Rx Pairs")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("smoothed_timeshifts.png", dpi=300, bbox_inches='tight')
    plt.show()
