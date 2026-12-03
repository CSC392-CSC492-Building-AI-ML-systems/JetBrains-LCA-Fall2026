import pybamm
import matplotlib.pyplot as plt

# Define the model name
model_name = "my li-ion model"

# Create the model instance
model = pybamm.lithium_ion.SPMe()
model.name = model_name

# Build the model
model.build_model()

# Create geometry
geometry = model.default_geometry

# Process parameters and set mesh
param = model.default_parameter_values
param.process_model(model)
param.process_geometry(geometry)

# Set mesh
mesh = pybamm.Mesh(geometry, model.default_submesh_types, model.default_var_pts)

# Discretise the model
disc = pybamm.Discretisation(mesh, model.default_spatial_methods)
disc.process_model(model)

# Create an experiment to run the simulation
experiment = pybamm.Experiment(
    [
        "Discharge at C/2 for 1 hour",
        "Rest for 10 minutes",
        "Charge at C/5 for 30 minutes",
    ]
)

# Set up and parameterise model for experiment
model_with_exp = pybamm.lithium_ion.SPMe()
model_with_exp.build_model()
param.process_model(model_with_exp)
param.process_geometry(geometry)
mesh = pybamm.Mesh(geometry, model_with_exp.default_submesh_types, model_with_exp.default_var_pts)
disc = pybamm.Discretisation(mesh, model_with_exp.default_spatial_methods)
disc.process_model(model_with_exp)

# Add experiment to model
model_with_exp = model_with_exp.with_experiment(experiment)

# Solve the model
solver = pybamm.CasadiSolver(mode="fast")
solution = solver.solve(model_with_exp, experiment.duration)

# Plot the solution dynamically
plt.figure(figsize=(10, 6))
plt.plot(solution["Time [s]"].entries, solution["Terminal voltage [V]"].entries)
plt.xlabel("Time [s]")
plt.ylabel("Terminal voltage [V]")
plt.title(f"{model_name} - Terminal Voltage vs Time")
plt.grid(True)
plt.show()