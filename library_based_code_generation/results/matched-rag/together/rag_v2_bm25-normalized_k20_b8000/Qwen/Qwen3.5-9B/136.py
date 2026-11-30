from dream import *

# Initialize simulation
sim = construct_A()

# Global settings
sim.setElectricFieldStrength(0.6)
sim.setElectronDensity(5e19)
sim.setTemperature(1e3)

# Ion species
ion_index = ionNameToIndex('D')
sim.setIonCharge(ion_index, 1)

# Grid settings
radial_grid = RadialGrid()
radial_grid.setMagneticFieldStrength(5)
radial_grid.setMinorRadius(0.22)
radial_grid.setWallRadius(0.22)
radial_grid.setNumberOfRadialPoints(1)
sim.setGrid(radial_grid)

# Runaway electron grid settings (enabled with specific parameters)
re_grid = _generateMomentumGrid()
re_grid.setNumberOfRadialPoints(50)
re_grid.setNumberOfMomentumPoints(100)
re_grid.setMaximumMomentum(0.5)
sim.setRunawayElectronGrid(re_grid)

# Physics models
sim.include('Dreicer')
sim.include('Avalanche')
sim.setAvalancheMode('fluid')
sim.setDreicerMethod('neural_network')

# Advection and initialization
sim.setAdvectionInterpolationMethod('flux_limiters')
sim.setInitializationMethod('isotropic')

# Initial profile
sim.setInitialProfile(1e15)

# Solver settings
sim.setSolver('nonlinear')
sim.setVerbose(True)
sim.setRelativeTolerance('runaway_electron_current_density', 1e-4)

# Fluid effects
sim.include('fluid')

# Time stepper
sim.setTimeStepperMaximumTime(1e-1)
sim.setTimeStepperNumberOfSteps(20)

# Save settings
sim.saveSettings('dream_settings.h5')

# Run simulation
runSimulation(sim)