import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pytransform3d.rotations import random_unit_quaternion
from pytransform3d.transform_manager import TransformManager
from pytransform3d.robots import RobotModel
from pytransform3d.visualizations import RobotVisualizer
from pytransform3d.spatial_transforms import screw_axis_from_parameters, screw_axis_from_matrix, screw_axis_to_parameters, screw_axis_to_matrix
from pytransform3d.spatial_transforms import adjoint_of_transformation, expmap_from_screw_axis
from pytransform3d.geometry import Point, Vector, Rotation

def visualize_wrench_on_robot():
    # Create a simple URDF-like structure manually since we don't have an external file
    # We will create a 6-DOF robot model programmatically for demonstration
    # In a real scenario, you would load from a .urdf file using:
    # robot_model = RobotModel.from_urdf_file("path/to/robot.urdf")
    
    # Define a simple 6-DOF robot structure (simplified for code generation)
    # Base -> Link1 -> Link2 -> Link3 -> Link4 -> Link5 -> Link6 -> TCP
    transforms = [
        # Base to Link1
        {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1]},
        # Link1 to Link2
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
        # Link2 to Link3
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
        # Link3 to Link4
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
        # Link4 to Link5
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
        # Link5 to Link6
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
        # Link6 to TCP
        {"translation": [0, 0, 0.5], "rotation": [0, 0, 0, 1]},
    ]
    
    # Create a dummy robot model (Note: pytransform3d RobotModel usually requires URDF parsing)
    # For this standalone script, we will simulate the robot structure using a TransformManager
    # and manually construct the visualization elements.
    
    tm = TransformManager()
    tm.add_transform("base", "link1", np.eye(4))
    tm.add_transform("link1", "link2", np.eye(4))
    tm.add_transform("link2", "link3", np.eye(4))
    tm.add_transform("link3", "link4", np.eye(4))
    tm.add_transform("link4", "link5", np.eye(4))
    tm.add_transform("link5", "link6", np.eye(4))
    tm.add_transform("link6", "tcp", np.eye(4))
    
    # Define joint angles (random for visualization)
    joint_angles = np.random.rand(6) * 0.5 - 0.25  # Small random angles
    
    # Define the wrench at TCP (Force and Torque)
    # Force: [Fx, Fy, Fz]
    # Torque: [Tx, Ty, Tz]
    wrench_tcp = np.array([10.0, 5.0, 2.0,  # Force
                           3.0, -2.0, 1.0]) # Torque
    
    # Define the spherical mass position relative to TCP (for visualization)
    mass_offset_tcp = np.array([0.1, 0.1, 0.1])
    
    # Get TCP transform relative to base
    tcp_transform = tm.get_transform("base", "tcp")
    
    # Calculate the wrench in the base frame using adjoint representation
    # W_base = Ad_T * W_tcp
    adjoint_tcp = adjoint_of_transformation(tcp_transform)
    wrench_base = adjoint_tcp @ wrench_tcp
    
    # Function to plot screw axis transformation
    def plot_screw_axis(ax, origin, direction, moment, color, label, length=1.0):
        # Screw axis parameters: (axis, moment)
        # axis is unit vector, moment is the moment of the force about the origin
        # We visualize the line and the force vector
        
        # Create points along the screw axis
        p1 = origin + direction * length
        p2 = origin - direction * length
        
        # Plot the axis line
        ax.plot([origin[0], p1[0]], [origin[1], p1[1]], [origin[2], p1[2]], color=color, linewidth=2, label=label)
        ax.plot([origin[0], p2[0]], [origin[1], p2[1]], [origin[2], p2[2]], color=color, linewidth=2)
        
        # Plot the force vector at the origin
        ax.quiver(origin[0], origin[1], origin[2], direction[0]*10, direction[1]*10, direction[2]*10, 
                  color=color, arrow_length_ratio=0.1, label=f"{label} Force")
        
        # Plot the moment vector (torque) at the origin
        ax.quiver(origin[0], origin[1], origin[2], moment[0]*0.5, moment[1]*0.5, moment[2]*0.5, 
                  color=color, arrow_length_ratio=0.1, label=f"{label} Torque")
        
        return ax

    # Create figure and axes
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set limits
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-2, 2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Wrench Visualization on 6-DOF Robot Arm')
    
    # Visualize Robot Links (Simplified as lines for this demo)
    # In a real URDF load, we would iterate through links and faces
    # Here we just draw the chain
    current_pos = np.array([0, 0, 0])
    current_rot = np.eye(3)
    
    # Draw links
    for i in range(6):
        # Apply joint rotation (simplified)
        # This is a placeholder for actual kinematics
        joint_rot = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) # Identity for simplicity
        current_rot = current_rot @ joint_rot
        
        # Move forward
        link_len = 0.5
        current_pos = current_pos + current_rot @ np.array([0, 0, link_len])
        
        # Draw link
        ax.plot([0, current_pos[0]], [0, current_pos[1]], [0, current_pos[2]], 'k-', linewidth=2)
        
        # Draw joint sphere
        ax.scatter([0], [0], [0], c='b', s=100)
        ax.scatter([current_pos[0]], [current_pos[1]], [current_pos[2]], c='b', s=100)
        
    # Draw TCP
    tcp_pos = current_pos
    ax.scatter([tcp_pos[0]], [tcp_pos[1]], [tcp_pos[2]], c='r', s=200, label='TCP')
    
    # Draw Spherical Mass
    mass_pos = tcp_pos + mass_offset_tcp
    ax.scatter([mass_pos[0]], [mass_pos[1]], [mass_pos[2]], c='g', s=300, label='Spherical Mass')
    
    # Visualize Wrench at TCP
    # Screw axis at TCP: origin is TCP, direction is force direction, moment is torque
    force_dir_tcp = wrench_tcp[:3]
    force_norm = np.linalg.norm(force_dir_tcp)
    if force_norm > 0:
        force_dir_tcp = force_dir_tcp / force_norm
    else:
        force_dir_tcp = np.array([0, 0, 1])
        
    moment_tcp = wrench_tcp[3:]
    
    plot_screw_axis(ax, tcp_pos, force_dir_tcp, moment_tcp, 'blue', 'Wrench @ TCP')
    
    # Visualize Wrench at Base
    # Screw axis at Base: origin is Base, direction is force direction, moment is torque
    force_dir_base = wrench_base[:3]
    force_norm_base = np.linalg.norm(force_dir_base)
    if force_norm_base > 0:
        force_dir_base = force_dir_base / force_norm_base
    else: