from dream import *

# Define physical parameters
E_field = 6.0  # V/m
n_e = 5e19     # m^-3
T_e = 100.0    # eV

# Define grid parameters
p_max = 1.0    # m_e*c
n_mom = 300
n_pitch = 20
t_sim = 1e-3   # seconds
n_steps = 20

# Construct the simulation
sim = construct_A()

# Set physical parameters
sim.setElectricField(E_field)
sim.setElectronDensity(n_e)
sim.setElectronTemperature(T_e)

# Set up momentum grid
mom_grid = _generateMomentumGrid(p_max, n_mom)
sim.setMomentumGrid(mom_grid)

# Set up pitch grid (custom biuniform grid for pitch angle)
pitch_grid = setBiuniformGrid(n_pitch)
sim.setPitchGrid(pitch_grid)

# Set up radial grid
radial_grid = RadialGrid()
sim.setRadialGrid(radial_grid)

# Set solver type and time stepper
sim.setSolverType('RunawayElectronDensity')
sim.setTimeStepper(TimeStepper())

# Set simulation time and number of steps
sim.setTime(t_sim)
sim.setNumberOfSaveSteps(n_steps)

# Initialize to equilibrium
sim.initializeToEquilibrium()

# Run the simulation
sim.runSimulation()

# Save output to HDF5 file
sim.save('output.h5')