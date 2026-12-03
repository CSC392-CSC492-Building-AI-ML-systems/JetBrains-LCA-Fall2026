from dream import *

# Initialize the simulation
sim = runSimulation()

# Stage 1: Initialization
print("Stage 1: Initialization")
radial_grid = RadialGrid()
sim.changeRadialGrid(radial_grid)
sim.addSetting("disable_runaway", True)
sim.addSetting("disable_hot_tail", True)
sim.run()
sim.saveSettings("init_settings.json")

# Stage 2: Ionization
print("Stage 2: Ionization")
ionization_temp = Temperature(1e6, 1e7)
sim.setIonization(ionization_temp)
sim.run()
sim.saveSettings("ionization_settings.json")

# Stage 3: Equilibration
print("Stage 3: Equilibration")
equil_temp = Temperature(1e7, 1e8)
sim.setTemperature(equil_temp)
electric_field = ElectricField(100)
sim.setElectricField(electric_field)
sim.run()
sim.saveSettings("equilibration_settings.json")

# Stage 4: Radiation
print("Stage 4: Radiation")
radiation_temp = Temperature(1e8, 1e9)
sim.setTemperature(radiation_temp)
sim.run()
sim.saveSettings("radiation_settings.json")

# Plotting results
print("Plotting Energy Balance")
plotEnergyBalance(sim)