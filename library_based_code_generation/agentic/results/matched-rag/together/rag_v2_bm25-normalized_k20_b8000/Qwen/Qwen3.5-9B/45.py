import blenderproc as bp
import bpy
import random
import os

def initialize_parser():
    parser = bp.ArgumentParser()
    parser.add_argument('--bop_dir', type=str, required=True, help='Path to the BOP datasets parent directory')
    parser.add_argument('--cc_textures', type=str, required=True, help='Path to CC textures')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--num_scenes', type=int, default=10, help='Number of scenes to generate')
    return parser.parse_args()

def create_room_and_lights():
    # Create room using primitive planes
    room_size = 5.0
    bpy.ops.mesh.primitive_plane_add(size=room_size, location=(0, 0, 0))
    bpy.ops.mesh.primitive_plane_add(size=room_size, location=(0, 0, room_size))
    bpy.ops.mesh.primitive_plane_add(size=room_size, location=(0, room_size, 0))
    bpy.ops.mesh.primitive_plane_add(size=room_size, location=(room_size, 0, 0))
    
    # Enable rigidbody for room planes
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.name.startswith('Plane'):
            obj.rigid_body = 'ACTIVE'
    
    # Create light plane and point light
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 3))
    bpy.ops.object.light_add(type='POINT', location=(0, 0, 4))
    bpy.data.objects['Light'].energy = 1000

def load_bop_objects(args):
    # Load BOP intrinsics
    intrinsics = load_bop_intrinsics(args.bop_dir)
    
    # Load objects from 'itodd' and 'tless' datasets
    for dataset in ['itodd', 'tless']:
        load_bop_scene(args.bop_dir, dataset)
    
    # Randomize materials and set physics
    random_sample_materials_for_each_obj()
    
    # Sample 6-DoF poses
    poses = sample_poses()
    
    # Assign random CC texture to room planes
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.name.startswith('Plane'):
            texture_path = os.path.join(args.cc_textures, f"texture_{random.randint(0, 100)}.jpg")
            if os.path.exists(texture_path):
                mat = obj.materials[0]
                mat.node_tree.nodes['Texture Image'].image.load()
                mat.node_tree.nodes['Texture Image'].image.path = texture_path
                mat.node_tree.links.new(mat.node_tree.nodes['Texture Image'].outputs['Color'], 
                                        mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
    
    # Check collisions, simulate physics and fix final poses
    check_if_setup_utilities_are_at_the_top()
    simulate_physics_and_fix_final_poses()
    
    # Create BVH tree for camera obstacle checks
    bvh_tree = get_node_connected_to_the_output_and_unlink_it()
    
    # Generate camera poses ensuring obstacles are at least 0.3m away
    camera_poses = []
    for _ in range(10):
        cam_loc = (random.uniform(-2, 2), random.uniform(-2, 2), random.uniform(1.5, 3))
        if min_and_max_point(cam_loc, 0.3):
            camera_poses.append(cam_loc)
    
    # Render pipeline settings
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.device = 'GPU'
    bpy.context.scene.cycles.samples = 128
    bpy.context.scene.render.film_transparent = False
    bpy.context.scene.render.resolution_x = 1024
    bpy.context.scene.render.resolution_y = 1024
    
    # Write data in BOP format
    write_bop(args.output_dir, intrinsics, poses, camera_poses)
    
    # Cleanup after scene
    hide_links_and_collision_inertial_objs()
    for obj in bpy.data.objects:
        obj.rigid_body = 'OFF'
        obj.hide_set(True)

def main():
    args = initialize_parser()
    bp.init()
    
    create_room_and_lights()
    load_bop_objects(args)
    
    for i in range(args.num_scenes):
        print(f"Generating scene {i+1}/{args.num_scenes}")
        load_bop_objects(args)
        # Additional rendering logic would go here based on specific pipeline requirements
        # For demonstration, we assume the pipeline is set up once and reused
    
    bp.shutdown()

if __name__ == "__main__":
    main()