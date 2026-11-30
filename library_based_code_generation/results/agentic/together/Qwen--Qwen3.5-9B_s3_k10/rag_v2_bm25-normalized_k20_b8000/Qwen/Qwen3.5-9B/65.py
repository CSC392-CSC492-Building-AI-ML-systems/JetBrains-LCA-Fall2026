from DREAM import *

def test_radial_transport(n_re, T_initial, T_final, dt, n_steps, ion_species, E_field, T_cold, enable_hot_tail):
    try:
        # Set up the radial grid
        radial_grid = RadialGrid()
        setGrid(radial_grid)
        
        # Set up the time stepper
        time_stepper = TimeStepper()
        time_stepper.setDt(dt)
        time_stepper.setNSteps(n_steps)
        
        # Set up ions
        ions = []
        for species in ion_species:
            ion = construct_A(species)
            ions.append(ion)
        
        # Set E_field and cold electron temperature
        setEField(E_field)
        cold_temp = ColdElectronTemperature(T_cold)
        setTemperature(cold_temp)
        
        # Enable hot tail grid if requested
        if enable_hot_tail:
            setHot(True)
        
        # Set up transport settings
        transport_settings = TransportSettings()
        transport_coeff_reader = TransportCoefficientReader()
        transport_coeff_reader.setConstantDiffusion()
        transport_settings.setReader(transport_coeff_reader)
        
        # Run simulation
        runSimulation(radial_grid, time_stepper, ions, transport_settings)
        
        # Check transport modes and hot tail grid status
        if enable_hot_tail:
            print("Hot tail grid is enabled.")
        else:
            print("Hot tail grid is disabled.")
        
        return True
        
    except TransportException as e:
        print(f"Transport exception occurred: {e}")
        return False

# Example usage
n_re = 1e19
T_initial = 100.0
T_final = 200.0
dt = 1e-6
n_steps = 1000
ion_species = ['H', 'He']
E_field = 1.0
T_cold = 10.0
enable_hot_tail = True

test_radial_transport(n_re, T_initial, T_final, dt, n_steps, ion_species, E_field, T_cold, enable_hot_tail)