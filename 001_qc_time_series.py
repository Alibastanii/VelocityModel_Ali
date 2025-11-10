"""
Quality control : check the result of the preprocessing
"""
import numpy as np
import matplotlib.pyplot as plt

npzin = 'out000_timeseries_smooth2.0.npz'

with np.load(npzin, 'r') as loader:
    for n, pathname in enumerate(loader['pathnames']):
    
        hdl, = plt.plot(
            loader['time_array'], 
            loader['data_array'][:, n], 
            label=pathname)
            
        plt.text(
            loader['time_array'][-1],
            loader['data_array'][-1, n], 
            pathname, color=hdl.get_color())

plt.legend()
plt.show()
# Save the plot as PNG (high resolution)
plt.savefig("my_plot01.png", dpi=300, bbox_inches='tight')
        
