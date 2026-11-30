from dream import *

# Initialize the simulation
sim = runSimulation()

# Define radial grid
rg = RadialGrid()
changeRadialGrid(rg)

# Define time steps
t_before_onset = tBeforeOnsetFromQCritAndPelletShardPosition()
t_before_onset_cold = tBeforeOnsetFromQCritAndTcoldFromOutput()
time_steps = [t_before_onset, t_before_onset_cold]

# Add ions
addSetting("ion", "H")

# Set up temperature and electric field
temp = Temperature()
setTemperature(temp)
efield = ElectricField()
setElectricField(efield)

# Disable runaway and hot-tail grid
disableRunawayGrid()
disableHotTailGrid()

# Stage 1: Initialization
addSetting("stage", "initialization")
sim.run()
saveSettings()

# Stage 2: Ionization
addSetting("stage", "ionization")
setIonization()
sim.run()
saveSettings()

# Stage 3: Equilibration
addSetting("stage", "equilibration")
sim.run()
saveSettings()

# Stage 4: Radiation
addSetting("stage", "radiation")
sim.run()
saveSettings()

# Plot results
plotEnergyBalance()
plotTemperature()