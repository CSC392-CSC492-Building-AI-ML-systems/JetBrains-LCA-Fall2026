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
    parser.set_blend_file(blend_path)

    # Load the blend file into the scene
    parser.load_blend()

    # Set a random HDRI from the haven directory as the background
    hdri_path = get_random_world_background_hdr_img_path_from_haven(haven_dir)
    parser.set_world_background(hdri_path)

    # Define a point light
    light_node = get_the_one_node_with_type("LIGHT")
    if light_node:
        light_node.location = (0, 0, 5)
        light_node.energy = 1000

    # Compute a point of interest
    poi = calc_vec_and_normals(parser.scene.objects)
    poi = min_and_max_point(poi)

    # Sample five camera poses around the point of interest
    poses = []
    for i in range(5):
        angle = (i / 5) * 2 * np.pi
        radius = 3.0
        x = poi[0] + radius * np.cos(angle)
        y = poi[1] + radius * np.sin(angle)
        z = poi[2] + 2.0
        poses.append([x, y, z])

    # Enable normal and depth rendering
    enable_depth_output(parser)
    parser.enable_normal_rendering()

    # Render the pipeline
    parser.render_pipeline()

    # Write the data to a .hdf5 container in the specified output directory
    write_to_hdf_file(parser, output_dir)

if __name__ == "__main__":
    main()