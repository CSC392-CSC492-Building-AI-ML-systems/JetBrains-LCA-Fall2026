import h5py
import numpy as np

# Initialize the DREAM simulation environment
from dream import DREAM

# Create a new simulation instance
sim = DREAM()

# Set physical parameters
sim.setElectricFieldStrength(10.0)  # Electric field strength in V/cm
sim.setElectronDensity(1e14)        # Electron density in cm^-3
sim.setTemperature(10.0)            # Temperature in eV

# Define momentum grid
momentum_grid = sim._generateMomentumGrid()

# Set up initial hot electron Maxwellian distribution
hot_dist = HotElectronDistribution()
hot_dist.setMomentumGrid(momentum_grid)
hot_dist.setTemperature(100.0)      # Hot electron temperature
sim.setHot(hot_dist)

# Include physical processes in the equation system
sim.include("Dreicer")
sim.include("Avalanche")

# Set up radial grid
radial_grid = RadialGrid()
radial_grid.setBiuniformGrid(100, 0.0, 100.0)  # 100 points from 0 to 100
sim.setCustomGrid(radial_grid)

# Disable the runaway electron grid
sim.setRunawayGrid(False)

# Set transport coefficients (Svensson model)
sim.setSvenssonTransportCoefficients()

# Configure the nonlinear solver
sim.setNonlinearSolver()

# Set time stepper parameters
sim.setTimeStepper()
sim.setTimeStep(1e-9)  # Time step in seconds

# Save simulation settings to an HDF5 file
with h5py.File("dream_simulation_settings.h5", "w") as f:
    f.create_dataset("electric_field_strength", data=sim.getElectricFieldStrength())
    f.create_dataset("electron_density", data=sim.getElectronDensity())
    f.create_dataset("temperature", data=sim.getTemperature())
    f.create_dataset("hot_electron_temperature", data=hot_dist.getTemperature())
    f.create_dataset("radial_grid_points", data=radial_grid.getPoints())
    f.create_dataset("time_step", data=sim.getTimeStep())
    f.attrs["runaway_grid_enabled"] = sim.getRunawayGrid()
    f.attrs["processes_included"] = ["Dreicer", "Avalanche"]

print("Simulation settings saved to dream_simulation_settings.h5")