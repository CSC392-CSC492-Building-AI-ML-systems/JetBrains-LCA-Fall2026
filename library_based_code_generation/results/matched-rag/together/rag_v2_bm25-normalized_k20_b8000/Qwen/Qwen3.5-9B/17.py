import numpy as np
from bluemira.codesolver import MagnetostaticSolver
from bluemira.geometry import Circle, Rectangle, Mesh
from bluemira.geometry.mesh import MeshOptions
from bluemira.codesolver.fenics import convert_mesh_to_fenics
from bluemira.codesolver.magnetostatic import define_source_term, calculate_magnetic_field
from bluemira.codesolver.theoretical import theoretical_field_single_coil

# Define parameters
coil_current = 1000  # Amperes
coil_radius = 0.5    # meters
coil_z = 0.0         # meters
enclosure_radius = 1.0  # meters
mesh_size = 0.05      # meters

# Create geometry
coil = Circle(center=(0, 0, coil_z), radius=coil_radius)
enclosure = Circle(center=(0, 0, 0), radius=enclosure_radius)

# Set mesh options
coil_mesh_options = MeshOptions(element_type="triangle", max_size=mesh_size)
enclosure_mesh_options = MeshOptions(element_type="triangle", max_size=mesh_size)

# Create meshes
coil_mesh = coil.create_mesh(coil_mesh_options)
enclosure_mesh = enclosure.create_mesh(enclosure_mesh_options)

# Create components
universe = []
universe.append(coil)
universe.append(enclosure)

# Create universe mesh
universe_mesh = Mesh(universe)

# Convert mesh for FEniCS
fenics_mesh = convert_mesh_to_fenics(universe_mesh)

# Instantiate solver
solver = MagnetostaticSolver(mesh=fenics_mesh)

# Define source term
source_term = define_source_term(coil, coil_current)

# Plot source term (simplified for code generation)
# In a real scenario, this would use matplotlib or similar
# plt.plot(source_term)
# plt.show()

# Solve problem
solution = solver.solve(source_term)

# Calculate magnetic field
B_field = calculate_magnetic_field(solution)

# Theoretical comparison along z-axis
z_axis_points = np.linspace(-1, 1, 100)
theoretical_z = theoretical_field_single_coil(z_axis_points, coil_current, coil_radius)
calculated_z = B_field.evaluate(z_axis_points, 0, 0)
diff_z = np.abs(calculated_z - theoretical_z)

# Theoretical comparison along radial path at z-offset
z_offset = 0.5
r_path = np.linspace(0, 0.8, 100)
theoretical_r = theoretical_field_single_coil(z_offset, r_path, coil_current, coil_radius)
calculated_r = B_field.evaluate(z_offset, r_path, 0)
diff_r = np.abs(calculated_r - theoretical_r)

# Plot differences (simplified for code generation)
# plt.figure()
# plt.plot(z_axis_points, diff_z)
# plt.title("Difference along z-axis")
# plt.show()
# plt.figure()
# plt.plot(r_path, diff_r)
# plt.title("Difference along radial path")
# plt.show()