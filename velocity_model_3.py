"""
Data Control: Plot absolute travel times and straight-ray velocities
for all Tx-Rx paths, using the .tt.txt file.
"""

import numpy as np
import matplotlib.pyplot as plt
from tomog.traveltimes import TravelTimes

# ====== Parameters
traveltime_file = "Timeofflight_at_start.tt.txt"  # your .tt.txt file
# No exclusion of any paths
exclude_paths = []  # <- keep empty

# ====== Load Travel Times
tt = TravelTimes().load(traveltime_file)

# ====== (Optional) Exclude paths (currently none)
for name1_name2 in exclude_paths:
    name1, name2 = name1_name2.split('-')
    assert name1 in tt.source_names or name1 in tt.receiver_names
    assert name2 in tt.source_names or name2 in tt.receiver_names    
    
    tt.delete_rays(
        ((tt.source_names[tt.source_indexs] == name1) & (tt.receiver_names[tt.receiver_indexs] == name2)) |
        ((tt.source_names[tt.source_indexs] == name2) & (tt.receiver_names[tt.receiver_indexs] == name1)),
    )    

# ====== Plotting
fig = plt.figure(figsize=(10, 5))

# Travel times
ax1 = fig.add_subplot(121, aspect=1.)
tt.show(ax1, which="time", linewidth=3)
tt.show_receivers_names(ax1)
tt.show_source_names(ax1)
ax1.set_title("Time along each ray path (straight)")

# Apparent velocities
ax2 = fig.add_subplot(122, aspect=1., sharex=ax1, sharey=ax1)
tt.show(ax2, which="velocity", linewidth=3)
tt.show_receivers_names(ax2)
tt.show_source_names(ax2)
ax2.set_title("Average velocity along each ray path (straight)")

# Reverse Y for standard orientation
ax1.invert_yaxis()
ax2.invert_yaxis()

plt.tight_layout()
plt.savefig("velocity_model_3.png", dpi=300, bbox_inches='tight')
plt.show()
