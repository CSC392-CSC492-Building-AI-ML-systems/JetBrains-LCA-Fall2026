import sys
from aedt.core import PyAEDT
from aedt.core.maxwell2d import Maxwell2D

def main():
    # Initialize PyAEDT in non-graphical mode
    aedt = PyAEDT()
    aedt.set_non_graphical_mode()

    # Create a new Maxwell 2D project
    project_name = "Maxwell2D_Transient_Project"
    design_name = "Maxwell2D_Design"
    aedt.create_project(project_name)
    aedt.insert_design(project_name, design_name, "Maxwell 2D")
    aedt.save_project(project_name)

    # Access the Maxwell 2D design
    maxwell = aedt.get_design(project_name, design_name)

    # Create a rectangle
    rect1 = maxwell.create_rectangle(0, 0, 10, 5)
    rect1_name = rect1.name

    # Duplicate the rectangle
    rect2 = maxwell.duplicate(rect1_name)
    rect2_name = rect2.name

    # Create an air region
    air_region = maxwell.create_air_region()
    air_region_name = air_region.name

    # Assign windings to the sheets (rectangles)
    maxwell.assign_windings([rect1_name, rect2_name])

    # Assign a balloon to the air region
    maxwell.assign_balloon(air_region_name)

    # Plot the model
    maxwell.plot_model()

    # Create a transient setup
    setup_name = "Transient_Setup"
    maxwell.create_transient_setup(setup_name)

    # Create a rectangular plot
    plot_name = "Rectangular_Plot"
    maxwell.create_rectangular_plot(plot_name)

    # Solve the model
    maxwell.solve_model()

    # Create output
    maxwell.create_output()

    # Plot using PyVista
    maxwell.plot_with_pyvista()

    # Generate the same plot outside AEDT
    maxwell.export_plot_to_file("output_plot.png")

    # Close AEDT
    aedt.close()

if __name__ == "__main__":
    main()