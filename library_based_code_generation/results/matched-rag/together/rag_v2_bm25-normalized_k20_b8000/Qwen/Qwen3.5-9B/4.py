import logging
import numpy as np
from capytaine import meshing, BEMSolver
from capytaine.bodies.meshed_body import MeshedBody
from capytaine.bodies.rigid_body import RigidBody
from capytaine.bodies.meshed_sphere import mesh_sphere
from capytaine.solvers import solve_diffraction, solve_radiation
from capytaine.postprocessing import free_surface_elevation
from matplotlib import animation as mpl_animation
from matplotlib import pyplot as plt

# 1. Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Parameters
sphere_radius = 1.0
sphere_center = np.array([0.0, 0.0, 0.0])
sphere_resolution = 10
wave_direction = np.array([1.0, 0.0, 0.0])
omega = 1.0
radiating_dof = 'surge'
free_surface_x_range = (-5.0, 5.0)
free_surface_y_range = (-5.0, 5.0)
free_surface_points = 50
camera_position = np.array([0.0, 0.0, 5.0])
animation_duration = 2.0
fps = 30

# 2. Create mesh and floating body
mesh = mesh_sphere(radius=sphere_radius, center=sphere_center, resolution=sphere_resolution)
body = RigidBody(mesh=mesh, dofs=['Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz'])

# 3. Extract immersed part
immersed_body = body.immersed_part()

# 4. Set up BEMSolver
solver = BEMSolver()

# 5. Solve diffraction problem
diffraction_result = solve_diffraction(
    solver=solver,
    body=immersed_body,
    wave_direction=wave_direction,
    omega=omega
)

# 6. Solve radiation problem
radiation_result = solve_radiation(
    solver=solver,
    body=immersed_body,
    radiating_dof=radiating_dof,
    omega=omega
)

# 7. Define free surface
x = np.linspace(free_surface_x_range[0], free_surface_x_range[1], free_surface_points)
y = np.linspace(free_surface_y_range[0], free_surface_y_range[1], free_surface_points)
X, Y = np.meshgrid(x, y)

# 8. Compute free surface elevation
diffraction_elevation = free_surface_elevation(diffraction_result, X, Y)
radiation_elevation = free_surface_elevation(radiation_result, X, Y)

# 9. Add incoming waves to diffraction elevation
incoming_wave = np.sin(omega * X * wave_direction[0] + omega * Y * wave_direction[1])
diffraction_elevation_with_incoming = diffraction_elevation + incoming_wave

# 10. Create animations
def create_animation(result, title, elevation_data, face_motions=None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Full sphere mesh
    ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], 
                    vertices=mesh.vertices, triangles=mesh.faces, alpha=0.5, color='gray')
    
    # Free surface
    surf = ax.plot_surface(X, Y, elevation_data, cmap='viridis', alpha=0.7)
    
    # Face motions (if provided)
    if face_motions is not None:
        # Normalize motions for visualization
        max_motion = np.max(np.abs(face_motions))
        if max_motion > 0:
            ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2] + face_motions, 
                            vertices=mesh.vertices, triangles=mesh.faces, alpha=0.3, color='red')
    
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=20, azim=45)
    
    # Animation function
    def init():
        ax.clear()
        ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], 
                        vertices=mesh.vertices, triangles=mesh.faces, alpha=0.5, color='gray')
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=45)
        return []

    def animate(frame):
        ax.clear()
        ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2], 
                        vertices=mesh.vertices, triangles=mesh.faces, alpha=0.5, color='gray')
        
        # Update free surface
        time = frame / fps
        current_elevation = elevation_data + np.sin(omega * X * wave_direction[0] + omega * Y * wave_direction[1] - omega * time)
        ax.plot_surface(X, Y, current_elevation, cmap='viridis', alpha=0.7)
        
        if face_motions is not None:
            max_motion = np.max(np.abs(face_motions))
            if max_motion > 0:
                ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2] + face_motions * np.sin(omega * time), 
                                vertices=mesh.vertices, triangles=mesh.faces, alpha=0.3, color='red')
        
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=45)
        return []

    ani = mpl_animation.FuncAnimation(fig, animate, init_func=init, frames=int(animation_duration * fps), 
                                      interval=1000/fps, blit=False)
    plt.show()
    return ani

# Run animations
create_animation(diffraction_result, "Diffraction Result", diffraction_elevation_with_incoming, 
                 face_motions=diffraction_result.body.dofs['Tx'].values)
create_animation(radiation_result, "Radiation Result", radiation_elevation, 
                 face_motions=radiation_result.body.dofs[radiating_dof].values)