from dream import DREAMSettings, TimeStepper, runSimulation, loadCODE, setSaveSettings, ElectricField, setGrid, setTemperature, formatTimeAndUnit, getTimeAndUnit

# Initialize settings
settings = DREAMSettings()

# Set simulation parameters
settings.setRunType("fluid")
settings.setKineticEquations(False)
settings.setSolverType("fluid")
settings.setSolverParameters({"max_steps": 1000, "dt": 1e-9})

# Set up radial grid
settings.setGrid({"r_min": 0.0, "r_max": 1.0, "n_r": 100})

# Set time stepper
settings.setTimeStepper(TimeStepper())
settings.setTimeStepperParameters({"dt": 1e-9, "max_dt": 1e-8})

# Add ions
settings.addIons({"ion_species": "deuterium", "density": 1e19, "temperature": 1e4})

# Set electric field and cold electron temperature
settings.setElectricField(ElectricField())
settings.setElectricFieldParameters({"E_parallel": 1e3})
settings.setTemperature({"T_cold": 1e4, "T_hot": 1e6})

# Set up hot tail grid
settings.setHotTailGrid({"n_hot": 50, "r_min_hot": 0.5, "r_max_hot": 1.0})

# Disable runaway grid
settings.setRunawayGrid(False)

# Set solver type and parameters
settings.setSolverType("fluid")
settings.setSolverParameters({"max_steps": 1000, "dt": 1e-9})

# Set save settings
setSaveSettings(settings, "output.h5")

# Run initial simulation
runSimulation(settings)

# Restart simulation twice
for restart in range(2):
    # Load settings from previous run
    settings = loadCODE("output.h5")
    
    # Adjust time stepper
    settings.setTimeStepperParameters({"dt": 1e-9 * (1 + restart * 0.1), "max_dt": 1e-8 * (1 + restart * 0.1)})
    
    # Save new settings to HDF5 file
    setSaveSettings(settings, f"output_restart_{restart + 1}.h5")
    
    # Run simulation
    runSimulation(settings)