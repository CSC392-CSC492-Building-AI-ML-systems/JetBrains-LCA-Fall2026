import pyaedt

# Set non-graphical mode
pyaedt.set_non_graphical_mode()

# Launch AEDT and 2D Extractor
aedt = pyaedt.Aedt("2D Extractor")

# Define variables
width = 0.5
height = 0.1
gap = 0.05
thickness = 0.01
substrate_thickness = 0.2
coating_thickness = 0.01
frequency = 1e9

# Create a new project
aedt.new_project()

# Create primitives
signal = aedt.create_primitive("Rectangle", [0, 0, width, height], "Signal")
ground = aedt.create_primitive("Rectangle", [-gap, 0, width + 2 * gap, height], "Ground")

# Create coplanar ground
coplanar_ground = aedt.create_primitive("Rectangle", [-gap, -gap, width + 2 * gap, height + 2 * gap], "CoplanarGround")

# Create reference ground plane
ref_ground = aedt.create_primitive("Rectangle", [-10, -10, 10, 10], "RefGround")

# Create dielectric
dielectric = aedt.create_primitive("Box", [0, -substrate_thickness, 0, width, height, substrate_thickness], "Dielectric")

# Create conformal coating
coating = aedt.create_primitive("Box", [0, -substrate_thickness - coating_thickness, 0, width, height, coating_thickness], "Coating")

# Assign conductor to signal
aedt.assign_conductor(signal, "Signal")

# Create reference ground
aedt.assign_conductor(ref_ground, "RefGround")

# Assign Huray model on the signal
aedt.assign_huray_model(signal, "Signal")

# Create setup
setup = aedt.create_setup("Setup1", [frequency, frequency * 2], "S")

# Analyze the setup
aedt.analyze(setup)

# Plot solution data
aedt.plot_solution_data(setup)

# Save the project
aedt.save_project()

# Close AEDT
aedt.close()