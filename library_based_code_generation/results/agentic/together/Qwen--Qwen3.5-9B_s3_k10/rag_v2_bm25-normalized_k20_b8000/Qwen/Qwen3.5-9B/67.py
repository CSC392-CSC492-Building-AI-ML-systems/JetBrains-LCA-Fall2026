import pyaedt

# Set non-graphical mode
pyaedt.set_non_gui_mode()

# Launch AEDT and 2D Extractor
aedt = pyaedt.Aedt("2D Extractor")

# Define variables
width = 0.5
height = 0.1
gap = 0.05
thickness = 0.01
substrate_thickness = 0.2
frequency = 1e9

# Create a new project
aedt.new_project()

# Create primitives for the CPWG structure
# Create signal (center conductor)
signal = aedt.create_primitive("Rectangle", x=0, y=0, z=0, width=width, height=thickness)

# Create coplanar ground (side grounds)
ground_left = aedt.create_primitive("Rectangle", x=-width/2 - gap, y=0, z=0, width=width + 2*gap, height=thickness)
ground_right = aedt.create_primitive("Rectangle", x=width/2 + gap, y=0, z=0, width=width + 2*gap, height=thickness)

# Create reference ground plane (bottom)
ref_ground = aedt.create_primitive("Rectangle", x=-width/2 - gap, y=0, z=-substrate_thickness, width=width + 2*gap, height=substrate_thickness)

# Create dielectric layer
dielectric = aedt.create_primitive("Rectangle", x=-width/2 - gap, y=0, z=thickness, width=width + 2*gap, height=substrate_thickness)

# Create conformal coating
coating = aedt.create_primitive("Rectangle", x=-width/2 - gap, y=0, z=thickness + thickness, width=width + 2*gap, height=thickness)

# Assign conductor to the signal
aedt.assign_conductor(signal, "Signal")

# Assign conductor to grounds
aedt.assign_conductor(ground_left, "Ground_Left")
aedt.assign_conductor(ground_right, "Ground_Right")
aedt.assign_conductor(ref_ground, "Ref_Ground")

# Assign Huray model to the signal
aedt.assign_huray_model(signal, frequency)

# Create setup
setup = aedt.create_setup("Setup1", frequency)

# Analyze the setup
aedt.analyze_setup(setup)

# Plot solution data
aedt.plot_solution_data(setup)

# Save the project
aedt.save_project()

# Close AEDT
aedt.close()