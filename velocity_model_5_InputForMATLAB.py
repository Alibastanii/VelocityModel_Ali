import numpy as np
from scipy.io import savemat

# ====== Input: tomography result saved by the Python inversion ======
npz_file = 'initial_velocity_model.npz'  # or your actual .npz filename
mat_file = 'velocity_model_for_matlab.mat'  # Output .mat file

# ====== Load .npz file ======
data = np.load(npz_file)

# Extract required fields
v_post = data['v_post']
dx = data['dx'].item()  # scalar
dy = data['dy'].item()
nx = data['nx'].item()
ny = data['ny'].item()
x0 = data['xedge_left'].item()
y0 = data['yedge_bottom'].item()
mask = data['mask']

# ====== Save to .mat file ======
mat_dict = {
    'v_post': v_post,
    'dx': dx,
    'dy': dy,
    'nx': nx,
    'ny': ny,
    'x0': x0,
    'y0': y0,
    'mask': mask
}

savemat(mat_file, mat_dict)
print(f"Saved to {mat_file}")
