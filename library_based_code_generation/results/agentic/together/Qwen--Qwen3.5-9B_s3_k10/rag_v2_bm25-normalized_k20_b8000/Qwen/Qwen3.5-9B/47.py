import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import simpeg
from simpeg import surveys, potentials, fields, maps
from simpeg.electromagnetics import dc
from simpeg import inversion
from simpeg import utils
from simpeg import regularization

# Set random seed for reproducibility
np.random.seed(42)

# 1. Define the 3D Space and Mesh
# Create a uniform mesh
n_cells = [50, 50, 50]
x_min, x_max = [-100, 100]
y_min, y_max = [-100, 100]
z_min, z_max = [-100, 100]

mesh = simpeg.mesh.TensorMesh([
    simpeg.mesh.Mesh1D(np.linspace(x_min, x_max, n_cells[0])),
    simpeg.mesh.Mesh1D(np.linspace(y_min, y_max, n_cells[1])),
    simpeg.mesh.Mesh1D(np.linspace(z_min, z_max, n_cells[2]))
])

# 2. Define the Ground Truth Model (Two Spheres)
# Background conductivity
sigma_bg = 0.01  # S/m

# Sphere 1: Conductive
center1 = np.array([20, 20, 20])
radius1 = 10
sigma1 = 1.0  # S/m

# Sphere 2: Resistive
center2 = np.array([-20, -20, -20])
radius2 = 15
sigma2 = 0.001  # S/m

# Create a function to calculate conductivity at any point
def get_sigma_true(x, y, z):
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

# Evaluate model on mesh nodes
sigma_true = get_sigma_true(mesh.xC[0], mesh.xC[1], mesh.xC[2])

# 3. Create Synthetic Dipole-Dipole Survey
# Source and receiver locations
src_loc = np.array([[0, 0, 0]])
rec_loc = np.array([[0, 0, 0]])

# Generate dipole-dipole survey
survey = dc.DipoleDipoleMesh(mesh, src_loc=src_loc, rec_loc=rec_loc)

# Calculate forward response
# We need to define the potential problem
prob = dc.DCProblem(mesh=mesh, sigma=sigma_true)
prob.survey = survey
prob.b = survey.dV

# Solve forward problem
solver = simpeg.electromagnetics.dc.DirectSolver()
prob.setup(solver=solver)
m_true = prob.model
data_true = prob.b

# 4. Define Inversion Parameters
# Active Cells Mapping
active_cells = maps.ActiveCells(mesh, active_cells=np.ones(mesh.nC, dtype=bool))

# Log Mapping (Exponential)
log_map = maps.ExpMap(mesh)

# Combine mappings
mapping = active_cells @ log_map

# Regularization
# We use a simple Tikhonov regularization (L2 norm) on the model
reg = regularization.Tikhonov(mapping, reference=1.0, weight=1.0)

# 5. Define Inversion Problem
# Create a linear inversion problem
inv_prob = dc.DCInvProb(mesh, sigma=sigma_true, survey=survey)

# 6. Perform Inversion
# Define inversion directives
directives = inversion.BaseInversion(
    reg=reg,
    max_iter=100,
    tol=1e-4,
    beta=1e-4,
    method='GaussNewton'
)

# Create the inversion object
inv = inversion.Inversion(inv_prob, directives=directives)

# Run inversion
m_inv = inv.run()

# Convert back from log space to linear space
sigma_inv = np.exp(m_inv)

# Apply active cells mask if necessary (though active_cells was used in mapping)
sigma_inv = sigma_inv * active_cells.mask

# 7. Visualization
# Create a grid for plotting
x_plot = np.linspace(x_min, x_max, 100)
y_plot = np.linspace(y_min, y_max, 100)
z_plot = np.linspace(z_min, z_max, 100)
X, Y, Z = np.meshgrid(x_plot, y_plot, z_plot, indexing='ij')

# Interpolate true and inverted models to the plot grid
def interpolate_model(model, x_plot, y_plot, z_plot):
    # Reshape model to (nx, ny, nz)
    model_reshaped = model.reshape(n_cells[0], n_cells[1], n_cells[2])
    # Interpolate
    points = np.array([mesh.xC[0], mesh.xC[1], mesh.xC[2]]).T
    values = model_reshaped.flatten()
    xi = np.array([x_plot, y_plot, z_plot]).T
    return griddata(points, values, xi, method='linear').reshape(x_plot.shape)

sigma_true_plot = interpolate_model(sigma_true, x_plot, y_plot, z_plot)
sigma_inv_plot = interpolate_model(sigma_inv, x_plot, y_plot, z_plot)

# Plot Vertical Cross-Section (X-Z plane at y=0)
y_slice = 0
idx_y = np.argmin(np.abs(y_plot - y_slice))

plt.figure(figsize=(12, 5))

# True Model Vertical Slice
plt.subplot(1, 2, 1)
plt.imshow(sigma_true_plot[:, idx_y, :], origin='lower', extent=[x_min, x_max, z_min, z_max], aspect='auto')
plt.colorbar(label='Conductivity (S/m)')
plt.title('True Model (Vertical Slice)')
plt.xlabel('X (m)')
plt.ylabel('Z (m)')

# Inverted Model Vertical Slice
plt.subplot(1, 2, 2)
plt.imshow(sigma_inv_plot[:, idx_y, :], origin='lower', extent=[x_min, x_max, z_min, z_max], aspect='auto')
plt.colorbar(label='Conductivity (S/m)')
plt.title('Inverted Model (Vertical Slice)')
plt.xlabel('X (m)')
plt.ylabel('Z (m)')

plt.tight_layout()
plt.savefig('inversion_vertical_slice.png')
plt.close()

# Plot Horizontal Cross-Section (X-Y plane at z=0)
z_slice = 0
idx_z = np.argmin(np.abs(z_plot - z_slice))

plt.figure(figsize=(12, 5))

# True Model Horizontal Slice
plt.subplot(1, 2, 1)
plt.imshow(sigma_true_plot[:, :, idx_z], origin='lower', extent=[x_min, x_max, y_min, y_max], aspect='auto')
plt.colorbar(label='Conductivity (S/m)')
plt.title('True Model (Horizontal Slice)')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')

# Inverted Model Horizontal Slice
plt.subplot(1, 2, 2)
plt.imshow(sigma_inv_plot[:, :, idx_z], origin='lower', extent=[x_min, x_max, y_min, y_max], aspect='auto')
plt.colorbar(label='Conductivity (S/m)')
plt.title('Inverted Model (Horizontal Slice)')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')

plt.tight_layout()
plt.savefig('inversion_horizontal_slice.png')
plt.close()

print("Inversion completed. Plots saved as 'inversion_vertical_slice.png' and 'inversion_horizontal_slice.png'.")