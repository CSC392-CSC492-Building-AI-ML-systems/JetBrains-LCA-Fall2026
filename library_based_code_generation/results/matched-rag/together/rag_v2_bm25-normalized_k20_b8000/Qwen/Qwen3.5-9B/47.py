import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import simpeg
from simpeg import surveys, potentials, fields, utils
from simpeg.electromagnetics import dc
from simpeg import inversion
from simpeg import mesh
from simpeg import expmap
from simpeg import mapping

# Set random seed for reproducibility
np.random.seed(42)

# 1. Create the 3D Mesh
# Define a simple 3D mesh
n_cells = [30, 30, 30]
x_min, x_max = -100, 100
y_min, y_max = -100, 100
z_min, z_max = -100, 100

mesh = mesh.TensorMesh([np.linspace(x_min, x_max, n_cells[0]),
                        np.linspace(y_min, y_max, n_cells[1]),
                        np.linspace(z_min, z_max, n_cells[2])])

# 2. Define the Ground Truth Model (Two Spheres)
# Background conductivity
sigma_bg = 0.01  # S/m

# Sphere 1: Conductive
center1 = np.array([0, 0, 0])
radius1 = 20
sigma1 = 1.0

# Sphere 2: Resistive
center2 = np.array([50, 50, 50])
radius2 = 15
sigma2 = 0.001

# Create a function to calculate conductivity
def get_sigma(x, y, z):
    sigma = np.ones_like(x) * sigma_bg
    # Sphere 1
    dist1 = np.sqrt((x - center1[0])**2 + (y - center1[1])**2 + (z - center1[2])**2)
    mask1 = dist1 < radius1
    sigma[mask1] = sigma1
    # Sphere 2
    dist2 = np.sqrt((x - center2[0])**2 + (y - center2[1])**2 + (z - center2[2])**2)
    mask2 = dist2 < radius2
    sigma[mask2] = sigma2
    return sigma

# Calculate sigma on mesh
sigma_model = get_sigma(mesh.xC, mesh.yC, mesh.zC)

# 3. Create Synthetic Dipole-Dipole Survey
# Define receiver and source locations
n_sources = 10
n_receivers = 10
x_src = np.linspace(-50, 50, n_sources)
y_src = np.zeros(n_sources)
z_src = np.zeros(n_sources)

x_rec = np.linspace(-50, 50, n_receivers)
y_rec = np.zeros(n_receivers)
z_rec = np.zeros(n_receivers)

# Create a dipole-dipole survey
survey = surveys.DipoleDipole(x_src, y_src, z_src, x_rec, y_rec, z_rec)

# 4. Forward Problem
# Create the DC solver
dc_survey = survey
dc_mesh = mesh
dc_sigma = sigma_model

# Create the forward operator
# Using DCAnalytic_Dipole_Dipole for the forward operator
# Note: In SimPEG, we typically use the DC solver class
from simpeg.electromagnetics import dc

# Create a DC solver instance
dc_solver = dc.DCSolver(mesh=dc_mesh, sigma=dc_sigma)

# Get the forward operator (Jacobian)
# We need to construct the forward operator A
# A = getA(dc_solver, dc_survey)
# However, SimPEG's DC inversion usually works with the DCInv class or by constructing A manually
# Let's use the standard approach with DCInv

# Create a DC inversion problem
# First, define the data
data = dc_solver.get_data(dc_survey)

# 5. Inversion Setup
# Define the active cells (the whole mesh for this example)
active_cells = mesh.all_cells

# Define the mapping: Log mapping + Exponential mapping
# We invert in log space, so the model is log(sigma)
# The mapping transforms the log model to sigma space
log_map = mapping.ExpMap(mesh)
log_map = mapping.ExpMap(mesh) # This is the exponential mapping

# Define the inversion problem
# We use Tikhonov regularization
inv_method = inversion.Tikhonov(
    mapping=log_map,
    active_cells=active_cells,
    regularization=inversion.L2Norm(mesh, active_cells=active_cells)
)

# Create the inversion problem
inv_prob = inversion.BaseProblem(
    m0=np.log(sigma_model), # Initial model in log space
    d=data,
    J=dc_solver.getJacobian(dc_survey),
    inv_method=inv_method
)

# 6. Perform Inversion
# Create an inversion object
inv = inversion.BaseInversion(inv_prob)

# Run the inversion
# We use a simple Gauss-Newton method
inv.run(method='GaussNewton', max_iter=50, tol=1e-4)

# Get the inverted model in log space
m_inv_log = inv.m

# Convert back to sigma space
sigma_inv = np.exp(m_inv_log)

# 7. Visualization
# Create a 2D slice for visualization (e.g., at z = 0)
z_slice = 0
idx_z = np.argmin(np.abs(mesh.zC - z_slice))

# Extract 2D grids
x_2d = mesh.xC[idx_z, :, :]
y_2d = mesh.yC[:, idx_z, :]
z_2d = mesh.zC[idx_z, :, :]

# Ground truth slice
sigma_gt_2d = sigma_model[idx_z, :, :]
# Inverted slice
sigma_inv_2d = sigma_inv[idx_z, :, :]

# Plotting
fig, axs = plt.subplots(1, 2, figsize=(15, 6))

# Ground Truth Plot
im_gt = axs[0].imshow(sigma_gt_2d, extent=[x_min, x_max, y_min, y_max], origin='lower', cmap='viridis')
axs[0].set_title('Ground Truth (Conductive & Resistive Spheres)')
axs[0].set_xlabel('X (m)')
axs[0].set_ylabel('Y (m)')
plt.colorbar(im_gt, ax=axs[0], label='Conductivity (S/m)')

# Inverted Model Plot
im_inv = axs[1].imshow(sigma_inv_2d, extent=[x_min, x_max, y_min, y_max], origin='lower', cmap='viridis')
axs[1].set_title('Inverted Model')
axs[1].set_xlabel('X (m)')
axs[1].set_ylabel('Y (m)')
plt.colorbar(im_inv, ax=axs[1], label='Conductivity (S/m)')

plt.tight_layout()
plt.show()

# Horizontal and Vertical Cross-sections
# Horizontal: X-Y plane at different Z levels
# Vertical: X-Z plane at different Y levels

# Horizontal Cross-sections
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, z_level in enumerate([0, 50]):
    idx_z = np.argmin(np.abs(mesh.zC - z_level))
    sigma_gt_h = sigma_model[idx_z, :, :]
    sigma_inv_h = sigma_inv[idx_z, :, :]
    
    im_gt_h = axes[i, 0].imshow(sigma_gt_h, extent=[x_min, x_max, y_min, y_max], origin='lower', cmap='viridis')
    axes[i, 0].set_title(f'Ground Truth Z={z_level}m')
    axes[i, 0].set_xlabel('X (m)')
    axes[i, 0].set_ylabel('Y (m)')
    plt.colorbar(im_gt_h, ax=axes[i, 0], label='Conductivity (S/m)')
    
    im_inv_h = axes[i, 1].imshow(sigma_inv_h, extent=[x_min, x_max, y_min, y_max], origin='lower', cmap='viridis')
    axes[i, 1].set_title(f'Inverted Z={z_level}m')
    axes[i, 1].set_xlabel('X (m)')
    axes[i, 1].set_ylabel('Y (m)')
    plt.colorbar(im_inv_h, ax=axes[i, 1], label='Conductivity (S/m)')

plt.tight_layout()
plt.show()

# Vertical Cross-sections (X-Z plane at Y=0)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, y_level in enumerate([0, 50]):
    idx_y = np.argmin(np.abs(mesh.yC - y_level))
    sigma_gt_v = sigma_model[:, idx_y, :]
    sigma_inv_v = sigma_inv[:, idx_y, :]
    
    im_gt_v = axes[i, 0].imshow(sigma_gt_v, extent=[x_min, x_max, z_min, z_max], origin='lower', cmap='viridis')
    axes[i,