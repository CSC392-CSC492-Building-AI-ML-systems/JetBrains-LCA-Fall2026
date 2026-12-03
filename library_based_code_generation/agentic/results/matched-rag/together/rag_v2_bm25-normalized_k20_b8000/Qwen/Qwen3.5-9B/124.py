import os
import tempfile
import shutil
from pyaedt import HFSS3DLayout

def main():
    # 1. Create a temporary folder and print its path
    temp_dir = tempfile.mkdtemp()
    print(f"Temporary folder path: {temp_dir}")

    # 2. Download an example file into the temporary folder
    # Assuming we download a standard example file name, adjust if necessary
    example_file_name = "example.hf3d"
    example_file_path = os.path.join(temp_dir, example_file_name)
    
    # Using the helper function provided in the prompt context
    check_and_download_file(example_file_name, temp_dir)

    # 3. Set non-graphical mode and launch AEDT in graphical mode using SI units
    app = HFSS3DLayout(non_graphical=False, units="SI")

    # 4. Initialize AEDT and launch HFSS 3D Layout
    # The constructor above already initializes the app, but we ensure the desktop is launched
    app.launch_desktop()

    # 5. If the AEDT file already exists, remove it and save the project in the temporary folder
    project_file_path = os.path.join(temp_dir, "project.hf3d")
    if os.path.exists(project_file_path):
        os.remove(project_file_path)
    
    # Save the project
    app.save_project(project_file_path)

    # 6. Print the boundaries from the setups object
    # Assuming 'setups' is a standard attribute or we access the first setup
    if hasattr(app, 'setups') and len(app.setups) > 0:
        setup = app.setups[0]
        print(f"Setup boundaries: {setup.boundaries}")
    else:
        print("No setups found.")

    # 7. Hide all nets and then make only two specified nets visible
    # Assuming net names are "Net1" and "Net2" as per typical examples
    net_names_to_show = ["Net1", "Net2"]
    
    # Hide all nets
    app.delete_all_nets()
    
    # Show specific nets
    for net_name in net_names_to_show:
        if net_name in app.nets:
            app.nets[net_name].show()

    # 8. Plot the two specified nets
    for net_name in net_names_to_show:
        if net_name in app.nets:
            app.plot_nets([net_name])

    # 9. Make all layers visible
    app.all_layers(show=True)

    # 10. Change the color of a specified layer
    # Assuming we change the color of a specific layer, e.g., "Layer1"
    layer_name = "Layer1"
    if layer_name in app.layers:
        app.layers[layer_name].color = "red"

    # 11. Disable the visibility of components for the top and bottom layers
    # Assuming layer names are "Top" and "Bottom"
    for layer_name in ["Top", "Bottom"]:
        if layer_name in app.layers:
            app.layers[layer_name].show = False

    # 12. Fit all so that all can be visualized
    app.fit_all()

    # 13. Close the project and release the desktop
    app.close_project()
    app.release_desktop()
    app.stop_app()

    # Clean up temporary folder
    shutil.rmtree(temp_dir)
    print("Project closed and temporary folder cleaned up.")

if __name__ == "__main__":
    main()