import sys
from PyAEDT import AedtSession, AedtProject, AedtDesign, AedtCircuit, AedtMechanical, AedtHFSS

def main():
    # Initialize session and set graphical mode
    session = AedtSession()
    session.set_graphical_mode(True)

    # Download and open project
    project_path = session.check_and_download_file("example_project.aedtproj")
    project = AedtProject(project_path)

    # Start HFSS with specified version
    hfss_version = "2024.1"
    hfss_design = project.start_hfss(hfss_version)

    # Start Circuit and add HFSS dynamic link
    circuit = project.start_circuit()
    hfss_link = circuit.add_hfss_dynamic_link(hfss_design)

    # Set up dynamic link options
    hfss_link.set_dynamic_link_options(enable_synchronous_update=True)

    # Create ports and excitations in Circuit
    port1 = hfss_link.create_port("Port1", "WavePort")
    excitation1 = hfss_link.create_excitation("Excitation1", port1, "1V")

    # Create setup and solve circuit
    setup = hfss_link.create_setup("Setup1", 1e9, 10)
    hfss_link.push_excitations_to_hfss()
    circuit.solve(setup)

    # Start Mechanical and copy bodies from HFSS
    mech_design = project.start_mechanical()
    mech_design.copy_bodies_from_hfss(hfss_design)

    # Get losses from HFSS and assign convection to Mechanical
    losses = hfss_design.get_losses("Setup1", "S11")
    mech_design.assign_convection("Body1", losses, "10 W/m^2K")

    # Plot model, solve, and plot thermal results
    mech_design.plot_model()
    thermal_setup = mech_design.create_thermal_setup("ThermalSetup1", 1e9, 10)
    mech_design.solve(thermal_setup)
    mech_design.plot_thermal_results("Temperature")

    # Release AEDT
    session.release_all()
    session.close()

if __name__ == "__main__":
    main()