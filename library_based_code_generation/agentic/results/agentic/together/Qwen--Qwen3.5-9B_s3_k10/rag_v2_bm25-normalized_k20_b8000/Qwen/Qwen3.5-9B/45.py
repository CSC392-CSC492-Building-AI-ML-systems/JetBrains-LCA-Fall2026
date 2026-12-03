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

def create_room():
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 0))
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 5))
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 5, 0))
    bpy.ops.mesh.primitive_plane_add(size=10, location=(5, 0, 0))
    
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            obj.rigid_body = 'ACTIVE'
    
    light_plane = bpy.data.objects.new("LightPlane", bpy.data.meshes.new("LightPlaneMesh"))
    light_plane_data = light_plane.data
    light_plane_data.from_mesh(bpy.data.meshes.new("LightPlaneMesh"))
    bpy.context.collection.objects.link(light_plane)
    
    point_light = bpy.data.objects.new("PointLight", bpy.data.lights.new("PointLight", type='POINT'))
    point_light.location = (0, 0, 4)
    bpy.context.collection.objects.link(point_light)

def load_bop_objects(args):
    bp.load_bop_scene(args.bop_dir, 'itodd')
    bp.load_bop_scene(args.bop_dir, 'tless')
    bp.load_bop_intrinsics(args.bop_dir)
    
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            obj.hide_viewport = True
            obj.hide_render = True

def sample_poses_function():
    return bp.sample_poses()

def render_scene(args, scene_idx):
    bp.get_node_connected_to_the_output_and_unlink_it()
    bp.load_and_create()
    
    bp.enable_depth_rendering(antialiasing=False)
    bp.set_max_samples_for_color_rendering(1024)
    
    bp.sample_poses()
    bp.random_sample_materials_for_each_obj()
    bp.set_physics()
    bp.sample_two_light_sources()
    
    room_objects = [obj for obj in bpy.data.objects if obj.type == 'MESH' and 'LightPlane' not in obj.name]
    for obj in room_objects:
        random_cc_texture = random.choice(os.listdir(args.cc_textures))
        obj.data.materials[0].texture_slot.texture.image.file_path = os.path.join(args.cc_textures, random_cc_texture)
    
    bp.sample_object_poses()
    bp.check_collisions()
    bp.simulate_physics_and_fix_final_poses()
    
    bp.create_bvh_tree_for_camera_obstacle_checks()
    bp.generate_camera_poses(min_distance=0.3)
    
    bp.render_pipeline()
    bp.write_data_in_bop_format(args.output_dir, scene_idx)
    
    bp.disable_rigidbody()
    bp.hide_objects()

def main():
    args = initialize_parser()
    create_room()
    load_bop_objects(args)
    
    for i in range(args.num_scenes):
        render_scene(args, i)

if __name__ == "__main__":
    main()