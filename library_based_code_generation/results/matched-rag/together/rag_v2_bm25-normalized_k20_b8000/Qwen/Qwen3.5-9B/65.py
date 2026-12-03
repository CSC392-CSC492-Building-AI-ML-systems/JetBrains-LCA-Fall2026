from DREAM import *

def test_radial_transport(n_re, T_initial, T_final, dt, n_steps, ion_species, E_field, T_cold, enable_hot_tail):
    try:
        # Load code and set basic parameters
        code = loadCODE("radial_transport_test")
        setTemperature(T_initial)
        setTemperature(T_final)
        
        # Set up radial grid
        radial_grid = RadialGrid()
        setGrid(radial_grid)
        
        # Set up time stepper
        time_stepper = TimeStepper(dt, n_steps)
        
        # Set up ions
        ions = construct_A(ion_species)
        
        # Set electric field and cold electron temperature
        setEField(E_field)
        cold_temp = ColdElectronTemperature(T_cold)
        setColdElectronTemperature(cold_temp)
        
        # Enable hot tail grid if requested
        if enable_hot_tail:
            setHot(True)
            hot_dist = HotElectronDistribution()
            setHotElectronDistribution(hot_dist)
        
        # Set up transport settings
        transport_settings = TransportSettings()
        transport_coeff_reader = TransportCoefficientReader()
        transport_settings.setTransportCoefficientReader(transport_coeff_reader)
        
        # Run simulation
        runSimulation(time_stepper, ions, transport_settings)
        
        print("Simulation completed successfully.")
        
    except TransportException as e:
        print(f"Transport exception occurred: {e}")
        raise