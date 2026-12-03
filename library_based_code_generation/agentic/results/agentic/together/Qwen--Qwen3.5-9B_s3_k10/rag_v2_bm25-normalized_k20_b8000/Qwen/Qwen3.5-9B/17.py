import numpy as np
from bluemira.geometry import Geometry
from bluemira.mesh import Mesh
from bluemira.solver import MagnetostaticSolver
from bluemira.fenics import convert_mesh_to_fenics
import matplotlib.pyplot as plt

# Define parameters for the coil and enclosure
coil_radius = 0.5
coil_height = 1.0
coil_current = 1000.0  # Amperes
enclosure_radius = 1.5
enclosure_height = 2.0

# Create the coil and enclosure using bluemira geometry tools
coil = Geometry.create_cylinder(radius=coil_radius, height=coil_height, center=(0, 0, 0))
enclosure = Geometry.create_cylinder(radius=enclosure_radius, height=enclosure_height, center=(0, 0, 0))

# Set mesh options for each
coil_mesh_options = {"size": 0.05}
enclosure_mesh_options = {"size": 0.1}

# Create components for the universe, enclosure, and coil
universe = Geometry.create_universe()
universe.add_component(enclosure, "enclosure")
universe.add_component(coil, "coil")

# Create a mesh and convert it for use in the FEniCS library
mesh = Mesh.create_mesh(universe, mesh_options=coil_mesh_options)
fenics_mesh = convert_mesh_to_fenics(mesh)

# Instantiate a magnetostatic solver and define the source term
solver = MagnetostaticSolver(mesh=fenics_mesh)
source_term = coil_current * coil.current_density()

# Plot the source term for visualization
plt.figure()
plt.plot(source_term)
plt.title("Source Term")
plt.xlabel("Position")
plt.ylabel("Current Density")
plt.show()

# Solve the magnetostatic problem
solution = solver.solve(source_term=source_term)

# Calculate the magnetic field
magnetic_field = solver.calculate_magnetic_field(solution)

# Theoretical values along the z-axis and radial path
def theoretical_field_z(z):
    return (coil_current * coil_radius**2) / (2 * z**3)

def theoretical_field_radial(r, z):
    return (coil_current * coil_radius**2) / (2 * (r**2 + z**2)**(3/2))

# Compare calculated and theoretical values along the z-axis
z_values = np.linspace(0.1, 1.0, 100)
calculated_z = magnetic_field[:, 0, 0]  # Assuming magnetic field is stored in a specific format
theoretical_z = theoretical_field_z(z_values)

plt.figure()
plt.plot(z_values, theoretical_z, label="Theoretical")
plt.plot(z_values, calculated_z, label="Calculated")
plt.plot(z_values, np.abs(theoretical_z - calculated_z), label="Difference")
plt.title("Magnetic Field Along Z-Axis")
plt.xlabel("Z")
plt.ylabel("Magnetic Field")
plt.legend()
plt.show()

# Compare calculated and theoretical values along a radial path at a certain z-offset
z_offset = 0.5
r_values = np.linspace(0.1, 1.0, 100)
calculated_r = magnetic_field[:, 0, z_offset]  # Assuming magnetic field is stored in a specific format
theoretical_r = theoretical_field_radial(r_values, z_offset)

plt.figure()
plt.plot(r_values, theoretical_r, label="Theoretical")
plt.plot(r_values, calculated_r, label="Calculated")
plt.plot(r_values, np.abs(theoretical_r - calculated_r), label="Difference")
plt.title("Magnetic Field Along Radial Path at Z-Offset")
plt.xlabel("R")
plt.ylabel("Magnetic Field")
plt.legend()
plt.show()