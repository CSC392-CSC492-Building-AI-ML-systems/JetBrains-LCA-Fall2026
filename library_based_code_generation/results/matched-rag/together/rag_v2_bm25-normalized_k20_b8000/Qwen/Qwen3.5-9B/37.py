import argparse
import os
import blenderproc as bp
import blenderproc.simulation as bpsim
import blenderproc.simulation.scene as bpscene
import blenderproc.simulation.rendering as bprender
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house_json", type=str, required=True, help="Path to the house.json file")
    parser.add_argument("--chair_path", type=str, required=True, help="Path to the chair object file")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save rendered data")
    args = parser.parse_args()

    # 1. Initialize blenderproc
    scene = bpscene.Scene()
    scene.load()

    # 2. Load objects from house.json using label mapping from csv
    # Assuming a standard setup where label_mapping.csv exists in the same directory as house.json
    house_json_path = args.house_json
    label_mapping_path = os.path.splitext(house_json_path)[0] + "_label_mapping.csv"
    
    if not os.path.exists(label_mapping_path):
        raise FileNotFoundError(f"Label mapping file not found: {label_mapping_path}")

    # Load scene from JSON
    scene.load_from_json(house_json_path)

    # Apply label mapping if necessary (assuming the JSON contains IDs that need mapping)
    # For this example, we assume the JSON is already compatible or we map based on a simple dictionary
    # In a real scenario, you would read the CSV and create a mapping dict
    # label_map = {}
    # with open(label_mapping_path, 'r') as f:
    #     for line in f:
    #         parts = line.strip().split(',')
    #         if len(parts) == 2:
    #             label_map[parts[0]] = parts[1]
    # # Apply mapping logic here if needed

    # 3. Load chair object and replace chairs
    chair_path = args.chair_path
    chair_objects = bpscene.get_all_mesh_objects(scene)
    chair_objects_to_replace = [obj for obj in chair_objects if obj.type == "chair"]

    if len(chair_objects_to_replace) > 0:
        # Load the new chair object
        new_chair = bpscene.load_and_create(chair_path)
        
        # Get floor objects to ignore collisions
        floor_objects = [obj for obj in chair_objects if obj.type == "floor"]
        
        for old_chair in chair_objects_to_replace:
            # Random rotation around Z-axis
            angle = np.random.uniform(0, 2 * np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                                 [np.sin(angle), np.cos(angle), 0],
                                 [0, 0, 1]])
            
            # Transform the new chair
            transformed_chair = bpscene.transform_and_colorize_object(new_chair, rotation, old_chair.location)
            
            # Replace the old chair with the transformed one
            # Note: replace_objects usually handles the replacement logic
            bpscene.replace_objects(old_chair, transformed_chair)
            # Remove the old chair from scene
            bpscene.remove_object(old_chair)

    # 4. Filter out invalid objects
    valid_objects = bpscene.visible_objects(scene)
    invalid_objects = [obj for obj in chair_objects if obj not in valid_objects]
    for obj in invalid_objects:
        bpscene.remove_object(obj)

    # 5. Make all Suncg objects emit light
    suncg_objects = [obj for obj in chair_objects if obj.type == "suncg"]
    bpscene.light_suncg_scene(suncg_objects)

    # 6. Initialize point sampler and BVH tree
    point_sampler = bpscene.PointSampler(scene)
    bvh_tree = bpscene.create_bvh_tree_multi_objects(chair_objects)

    # 7. Sample camera poses
    # Ensure obstacles are at least 1 meter away and view covers 40%
    camera_poses = point_sampler.sample_camera_poses(
        bvh_tree=bvh_tree,
        min_distance=1.0,
        min_coverage=0.4,
        num_poses=100
    )

    # Add camera poses to the scene
    for pose in camera_poses:
        bpscene.add_camera_pose(pose)

    # 8. Enable rendering options
    bprender.enable_normal_rendering(scene)
    bprender.enable_depth_rendering(scene)
    bprender.enable_segmentation_rendering(scene)
    bprender.add_alpha_channel(scene)

    # 9. Render the scene
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    bprender.render_scene(scene, output_dir=output_dir, file_format="hdf5")

if __name__ == "__main__":
    main()