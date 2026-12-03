from dream import *

# Initialize simulation settings
settings = construct_A()

# Global parameters
settings.setElectricFieldStrength(0.6)  # V/m
settings.setElectronDensity(5e19)      # m^-3
settings.setTemperature(1e3)           # eV

# Ion species
settings.addIon('D', charge=1, fullyIonized=True)

# Grid settings
radial_grid = RadialGrid()
radial_grid.setMagneticFieldStrength(5)
radial_grid.setMinorRadius(0.22)
radial_grid.setWallRadius(0.22)
radial_grid.setNumberOfRadialPoints(1)
settings.setGrid(radial_grid)

# Runaway electron grid settings (conditionally enabled as per instruction implication)
re_grid = _generateMomentumGrid()
re_grid.setNumberOfRadialPoints(50)
re_grid.setNumberOfMomentumPoints(100)
re_grid.setMaximumMomentum(0.5)
settings.setRunawayElectronGrid(re_grid)

# Physics models
settings.setHotTailGridEnabled(False)
settings.setCollisionFrequencyMode('ultra-relativistic')
settings.setDreicer('neural_network')
settings.setAvalanche('fluid')
settings.include('Dreicer')
settings.include('Avalanche')

# Initial conditions
settings.setInitialProfile(1e15)
settings.setInitializationMethod('isotropic')

# Numerical methods
settings.setAdvectionInterpolationMethod('flux_limiters')
settings.setSolver('nonlinear')
settings.setVerbose(True)
settings.setRelativeToleranceRunawayCurrentDensity(1e-4)

# Fluid effects
settings.include('fluid')

# Time stepping
settings.setMaximumTime(1e-1)
settings.setNumberOfTimeSteps(20)

# Save settings to HDF5
settings.save('dream_settings.h5')

# Run simulation
runSimulation()