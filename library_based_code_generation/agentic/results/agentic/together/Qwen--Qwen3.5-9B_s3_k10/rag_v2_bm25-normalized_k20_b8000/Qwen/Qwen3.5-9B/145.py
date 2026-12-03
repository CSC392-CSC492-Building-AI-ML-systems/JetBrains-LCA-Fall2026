import h5py
import numpy as np

# Initialize the DREAM simulation environment
from dream import DREAM

# Create a new simulation instance
sim = DREAM()

# Set physical parameters
sim.setElectricFieldStrength(100.0)  # V/cm
sim.setElectronDensity(1e14)         # cm^-3
sim.setElectronTemperature(10.0)     # keV

# Define momentum grid
momentum_grid = sim._generateMomentumGrid()

# Set up initial hot electron Maxwellian distribution
hot_dist = HotElectronDistribution()
hot_dist.setDistributionFunction(HotElectronDistributionFunction())
hot_dist.setMomentumGrid(momentum_grid)
sim.setHot(hot_dist)

# Include physics processes
sim.include("Dreicer")
sim.include("Avalanche")

# Set up radial grid
radial_grid = RadialGrid()
sim.setRadialGrid(radial_grid)

# Disable the runaway electron grid
sim.setRunawayGrid(False)

# Set transport coefficients
sim.setSvenssonTransportCoefficients()

# Configure the nonlinear solver
sim.setNonlinearSolver()

# Set time stepper
sim.setTimeStepper()

# Save settings to HDF5 file
with h5py.File("dream_simulation_settings.h5", "w") as f:
    sim.saveSettings(f)