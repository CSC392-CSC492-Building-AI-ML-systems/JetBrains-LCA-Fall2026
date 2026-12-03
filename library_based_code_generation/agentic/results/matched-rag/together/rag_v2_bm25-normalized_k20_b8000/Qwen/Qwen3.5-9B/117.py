import argparse
import os
import sys
import numpy as np
import blenderproc as bp
import blenderproc.simulation as bpsim
import blenderproc.render as procrender
import h5py

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_file", type=str, required=True, help="Path to the .obj file")
    parser.add_argument("--texture_dir", type=str, required=True, help="Directory containing texture files")
    parser.add_argument("--object_mapping", type=str, required=True, help="JSON string mapping object names to labels")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the .hdf5 file")
    args = parser.parse_args()

    # Initialize BlenderProc
    bp.init()

    # Load scene from OBJ and textures
    scene = bp.load_and_create(args.obj_file, texture_directory=args.texture_dir)

    # Parse object mapping
    import json
    object_mapping = json.loads(args.object_mapping)

    # Label objects based on mapping
    for node in scene.nodes:
        if node.type == "MESH":
            name = node.name
            if name in object_mapping:
                node.label = object_mapping[name]
            else:
                node.label = "unknown"

    # Separate walls, floors, and ceilings
    # Assuming we can identify them by name or bounding box logic here
    # For demonstration, we will just ensure they are distinct objects (already true in BlenderProc)
    # We will assign specific labels if names match common patterns
    for node in scene.nodes:
        if node.type == "MESH":
            name_lower = node.name.lower()
            if "wall" in name_lower:
                node.label = "wall"
            elif "floor" in name_lower:
                node.label = "floor"
            elif "ceiling" in name_lower:
                node.label = "ceiling"

    # Make lamp and ceiling objects emit light
    for node in scene.nodes:
        if node.type == "MESH":
            name_lower = node.name.lower()
            if "lamp" in name_lower or "light" in name_lower:
                node.is_emitting = True
            if node.label == "ceiling":
                # Optional: add emissive material or light source if not already present
                pass

    # Create BVH tree containing all objects
    bvh_tree = bp.create_bvh_tree_multi_objects(scene.nodes)

    # Sample camera locations and rotations
    camera_poses = []
    floor_height = 0.0
    for node in scene.nodes:
        if node.label == "floor":
            min_p, max_p = bp.min_and_max_point(node.mesh)
            floor_height = max_p[2]
            break

    if floor_height == 0.0:
        floor_height = 1.0  # Default if no floor found

    # Simple ray casting to check obstacles
    def is_path_clear(pos, rot, distance=5.0):
        # Create a temporary camera node to cast rays
        cam_node = bp.get_node_connected_to_the_output_and_unlink_it(scene, "CAMERA")
        if cam_node is None:
            cam_node = bp.create_camera_node()
            scene.nodes.append(cam_node)
        
        cam_node.position = np.array(pos)
        cam_node.rotation = rot
        cam_node.focal_length = 50.0
        
        # Cast a ray forward
        forward = np.array([0, 0, 1])
        ray_origin = pos
        ray_direction = rot @ forward
        
        # Check for intersections
        hit, hit_pos = bp.scene_ray_cast(scene, ray_origin, ray_direction, distance)
        if hit:
            return False
        return True

    # Generate random poses above floor
    num_samples = 100
    for _ in range(num_samples):
        x = np.random.uniform(-5, 5)
        y = np.random.uniform(2, 4)  # Above floor
        z = np.random.uniform(2, 4)
        pos = np.array([x, y, z])
        
        # Random rotation (yaw)
        yaw = np.random.uniform(0, 2 * np.pi)
        rot = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        if is_path_clear(pos, rot):
            score = bp.scene_coverage_score(scene, pos, rot)
            if score > 0.5:  # Threshold for coverage
                camera_poses.append((pos, rot))

    # Add valid camera poses to scene
    for pos, rot in camera_poses:
        cam_node = bp.create_camera_node()
        cam_node.position = pos
        cam_node.rotation = rot
        cam_node.focal_length = 50.0
        scene.nodes.append(cam_node)

    # Enable rendering modes
    procrender.enable_normal_rendering()
    procrender.enable_depth_rendering()
    procrender.enable_segmentation_rendering()

    # Render scene
    output_path = os.path.join(args.output_dir, "scene_data.hdf5")
    os.makedirs(args.output_dir, exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        procrender.render_scene(scene, f)

    bp.shutdown()

if __name__ == "__main__":
    main()