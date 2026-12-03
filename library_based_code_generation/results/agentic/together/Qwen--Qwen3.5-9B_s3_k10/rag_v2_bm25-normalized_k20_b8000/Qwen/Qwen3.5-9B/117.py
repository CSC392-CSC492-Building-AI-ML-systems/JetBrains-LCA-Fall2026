import argparse
import os
import sys
import numpy as np
import blenderproc as bp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_file", type=str, required=True, help="Path to the .obj file")
    parser.add_argument("--texture_dir", type=str, required=True, help="Directory containing texture files")
    parser.add_argument("--object_mapping", type=str, required=True, help="Comma-separated mapping of object names to labels (e.g., 'wall:wall,floor:floor,ceiling:ceiling')")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the .hdf5 file")
    parser.add_argument("--num_cameras", type=int, default=100, help="Number of camera poses to sample")
    args = parser.parse_args()

    # Initialize blenderproc
    bp.init()

    # Load scene from OBJ and textures
    scene = bp.load_and_create(args.obj_file, args.texture_dir)

    # Parse object mapping
    mapping_dict = {}
    for pair in args.object_mapping.split(','):
        if ':' in pair:
            name, label = pair.split(':')
            mapping_dict[name.strip()] = label.strip()

    # Label objects based on mapping
    for obj in scene.objects:
        if obj.name in mapping_dict:
            obj.label = mapping_dict[obj.name]

    # Separate walls, floors, and ceilings into distinct objects
    # Assuming 'wall', 'floor', 'ceiling' are in the mapping or object names
    for obj in scene.objects:
        if obj.label == 'wall':
            obj.is_wall = True
        elif obj.label == 'floor':
            obj.is_floor = True
        elif obj.label == 'ceiling':
            obj.is_ceiling = True

    # Assign appropriate labels and properties
    for obj in scene.objects:
        if obj.label == 'wall':
            obj.color = [0.8, 0.8, 0.8]
        elif obj.label == 'floor':
            obj.color = [0.5, 0.5, 0.5]
        elif obj.label == 'ceiling':
            obj.color = [0.9, 0.9, 0.9]

    # Make lamp and ceiling objects emit light
    for obj in scene.objects:
        if obj.label == 'lamp' or obj.label == 'ceiling':
            obj.is_emissive = True
            obj.emission_strength = 100.0

    # Create a bounding volume hierarchy (BVH) tree containing all objects
    bvh_tree = bp.create_bvh_tree_multi_objects(scene.objects)

    # Sample camera locations and rotations
    floor_height = min([obj.min_point[2] for obj in scene.objects if obj.label == 'floor'])
    camera_poses = []
    
    for _ in range(args.num_cameras):
        # Random position above floor
        x = np.random.uniform(-5, 5)
        y = np.random.uniform(1, 3)
        z = np.random.uniform(1, 3)
        pose = np.array([x, y, z])
        
        # Check for obstacles in front of camera
        is_clear = True
        for obj in scene.objects:
            if obj.label not in ['wall', 'floor', 'ceiling']:
                # Simple ray cast check
                if bp.scene_ray_cast(pose, [0, 0, 1], obj):
                    is_clear = False
                    break
        
        if is_clear:
            # Check scene coverage score
            coverage = bp.scene_coverage_score(pose, scene)
            if coverage > 0.5:  # Threshold for acceptable coverage
                camera_poses.append(pose)

    # Add valid camera poses
    for pose in camera_poses:
        scene.add_camera(pose, [0, 0, 1])

    # Enable normal, depth, and segmentation rendering
    scene.enable_rendering("normal")
    scene.enable_rendering("depth")
    scene.enable_rendering("segmentation")

    # Render the scene
    bp.render(scene)

    # Write data to .hdf5 file
    output_path = os.path.join(args.output_dir, "scene_data.hdf5")
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # Save scene data to HDF5
    scene.save_to_hdf5(output_path)

    bp.shutdown()

if __name__ == "__main__":
    main()