import os
import random
import numpy as np
import blenderproc as bp

def main():
    # Initialize arguments
    blend_path = "path/to/your/file.blend"
    haven_dir = "path/to/haven"
    output_dir = "path/to/output"

    # Initialize the parser and blenderproc
    parser = bp.init()
    
    # Load the blend file
    load_blend(parser, blend_path)
    
    # Set a random HDRI from the haven directory as the background
    hdri_path = get_random_world_background_hdr_img_path_from_haven(haven_dir)
    parser.set_world_background(hdri_path)
    
    # Define a point light
    light_node = get_the_one_node_with_type(parser, "LIGHT")
    if light_node is not None:
        # Set location (example: 0, 0, 5)
        parser.set_node_attribute(light_node, "location", [0, 0, 5])
        # Set energy level (example: 1000)
        parser.set_node_attribute(light_node, "energy", 1000)
    
    # Compute a point of interest
    poi = np.array([0.0, 0.0, 2.0])
    
    # Sample five camera poses around the point of interest
    camera_poses = []
    for i in range(5):
        angle = 2 * np.pi * i / 5
        radius = 3.0
        x = poi[0] + radius * np.cos(angle)
        y = poi[1] + radius * np.sin(angle)
        z = poi[2] + 1.0
        camera_poses.append([x, y, z])
    
    # Enable normal and depth rendering
    enable_depth_output(parser)
    parser.enable_normal_output()
    
    # Render the pipeline
    parser.render()
    
    # Write the data to a .hdf5 container in the specified output directory
    write_to_hdf_file(parser, output_dir)

if __name__ == "__main__":
    main()