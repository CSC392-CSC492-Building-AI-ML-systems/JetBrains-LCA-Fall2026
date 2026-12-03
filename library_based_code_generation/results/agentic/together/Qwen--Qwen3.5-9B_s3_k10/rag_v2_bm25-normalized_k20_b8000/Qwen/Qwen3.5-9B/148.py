import sys
from PyAEDT.aedt.core import LaunchAedt, get_version_and_release, move_and_connect_to, ReleaseAedtObject, SetupCircuit, Mechanical, SetupHFSS, release, Release, solve, HfssSimulationSetup, SetupHFSSAuto, create_hfss_setup

def main():
    # Set graphical mode
    LaunchAedt()
    
    # Download and open a project
    project_path = "C:/Users/Public/Documents/AEDT/Projects/Example.aedtproj"
    if not check_and_download_file(project_path):
        print("Failed to download project.")
        return
    
    # Start HFSS with a specified version
    version = "2023.1"
    hfss = move_and_connect_to(project_path, version, "HFSS")
    
    # Start Circuit and add HFSS dynamic link component
    circuit = SetupCircuit(hfss)
    hfss_dynamic_link = circuit.add_hfss_dynamic_link()
    
    # Set up dynamic link options
    hfss_dynamic_link.set_dynamic_link_options()
    
    # Create ports and excitations
    hfss_dynamic_link.create_port()
    hfss_dynamic_link.create_excitation()
    
    # Create a setup and solve the circuit
    hfss_setup = create_hfss_setup(hfss)
    circuit.solve()
    
    # Push excitations to the HFSS model
    hfss.push_excitations()
    
    # Start Mechanical and copy bodies from the HFSS project
    mech = Mechanical(hfss)
    mech.copy_bodies_from_hfss()
    
    # Get losses from HFSS
    losses = hfss.get_losses()
    
    # Assign convection to Mechanical
    mech.assign_convection(losses)
    
    # Plot the model
    mech.plot_model()
    
    # Solve and plot thermal results
    mech.solve()
    mech.plot_thermal_results()
    
    # Release AEDT
    ReleaseAedtObject()
    release()
    Release()

if __name__ == "__main__":
    main()