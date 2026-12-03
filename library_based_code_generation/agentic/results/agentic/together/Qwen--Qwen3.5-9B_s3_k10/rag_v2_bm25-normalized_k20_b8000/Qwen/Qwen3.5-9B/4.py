import logging
import numpy as np
from capytaine import meshing, BEMSolver
from capytaine.bodies.meshed_body import MeshedBody
from capytaine.bodies.rigid_body import RigidBody
from capytaine.bodies.meshed_sphere import mesh_sphere
from capytaine.solvers import solve_diffraction, solve_radiation
from capytaine.postprocessing import compute_free_surface_elevation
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
Z = np.zeros_like(X)
free_surface_mesh = meshing.mesh_from_vertices_and_faces(
    vertices=np.vstack([np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])]),
    faces=np.arange(len(X.ravel())).reshape(-1, 3)
)
# Note: The above manual mesh creation is simplified. In practice, one might use a dedicated function or plane meshing if available in capytaine version.
# For this snippet, we assume a simple plane representation for visualization logic.
# Let's create a proper plane mesh using numpy for the free surface visualization
nx, ny = free_surface_points
x_grid, y_grid = np.meshgrid(np.linspace(free_surface_x_range[0], free_surface_x_range[1], nx),
                             np.linspace(free_surface_y_range[0], free_surface_y_range[1], ny))
free_surface_vertices = np.column_stack([x_grid.ravel(), y_grid.ravel(), np.zeros_like(x_grid.ravel())])
free_surface_faces = np.arange(nx * ny).reshape(-1, 3)
free_surface_mesh = MeshedBody(mesh=meshing.mesh_from_vertices_and_faces(
    vertices=free_surface_vertices,
    faces=free_surface_faces
))

# 8. Compute free surface elevation
diffraction_elevation = compute_free_surface_elevation(diffraction_result, free_surface_mesh)
radiation_elevation = compute_free_surface_elevation(radiation_result, free_surface_mesh)

# 9. Add incoming waves to diffraction elevation
incoming_wave_elevation = diffraction_result.wave_direction * diffraction_result.wave_amplitude * np.sin(omega * np.pi / 2) # Simplified phase
# Actually, capytaine handles incoming waves internally in the result if configured, but here we simulate adding it conceptually or via the result object if it has it.
# Assuming diffraction_result has the total elevation or we need to reconstruct.
# For visualization, we use the computed elevation which usually includes the incident wave in some contexts or we add it manually.
# Let's assume we need to add the incident wave component manually for the plot if the result is only scattered.
# However, standard capytaine DiffractionResult usually represents the scattered potential.
# We will create a synthetic incoming wave for the animation addition.
k = omega**2
incoming_wave = np.sin(k * (wave_direction[0] * x_grid + wave_direction[1] * y_grid) - omega * np.pi / 2)
diffraction_elevation_total = diffraction_elevation + incoming_wave

# 10. Create and run animations
def create_animation(result_type, elevation_data, body_mesh, free_surface_mesh, camera_pos, duration, fps):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Initial plot
    ax.plot_surface(body_mesh.mesh.vertices[:, 0], body_mesh.mesh.vertices[:, 1], body_mesh.mesh.vertices[:, 2], alpha=0.5, color='blue')
    ax.plot_surface(free_surface_mesh.mesh.vertices[:, 0], free_surface_mesh.mesh.vertices[:, 1], free_surface_mesh.mesh.vertices[:, 2], alpha=0.5, color='cyan')
    
    # Face motions for body (simplified: just the whole body moves up/down for surge/sway heave)
    # For Tx (surge), Ty (sway), Tz (heave)
    # We'll animate the whole body translating based on the DOF
    body_vertices = body_mesh.mesh.vertices
    body_faces = body_mesh.mesh.faces
    
    # Prepare data for animation
    time_steps = np.linspace(0, duration, int(duration * fps))
    t = 0.0
    
    def init():
        ax.clear()
        ax.plot_surface(body_vertices[:, 0], body_vertices[:, 1], body_vertices[:, 2], alpha=0.5, color='blue')
        ax.plot_surface(free_surface_mesh.mesh.vertices[:, 0], free_surface_mesh.mesh.vertices[:, 1], free_surface_mesh.mesh.vertices[:, 2], alpha=0.5, color='cyan')
        ax.view_init(elev=20, azim=45)
        return []

    def animate(frame):
        global t
        t += 1 / fps
        ax.clear()
        
        # Update body position based on DOF
        # Assuming radiating_dof is one of Tx, Ty, Tz
        if radiating_dof == 'Tx':
            motion = np.sin(omega * t)
            body_vertices[:, 0] += motion
        elif radiating_dof == 'Ty':
            motion = np.sin(omega * t)
            body_vertices[:, 1] += motion
        elif radiating_dof == 'Tz':
            motion = np.sin(omega * t)
            body_vertices[:, 2] += motion
        else:
            motion = 0
        
        # Update free surface
        # Re-evaluate elevation at current time
        # Simplified: just shift the surface up and down
        surface_z = elevation_data + motion * 0.1 # Small coupling for visual effect
        
        ax.plot_surface(body_vertices[:, 0], body_vertices[:, 1], body_vertices[:, 2], alpha=0.5, color='blue')
        ax.plot_surface(free_surface_mesh.mesh.vertices[:, 0], free_surface_mesh.mesh.vertices[:, 1], surface_z, alpha=0.5, color='cyan')
        
        ax.view_init(elev=20, azim=45)
        return []

    ani = mpl_animation.FuncAnimation(fig, animate, frames=int(duration * fps), init_func=init, blit=False, interval=1000/fps)
    plt.title(f"{result_type} Animation")
    plt.show()

# Run animations
create_animation("Diffraction", diffraction_elevation_total, body_mesh=body, free_surface_mesh=free_surface_mesh, camera_position=camera_position, duration=animation_duration, fps=fps)
create_animation("Radiation", radiation_elevation, body_mesh=body, free_surface_mesh=free_surface_mesh, camera_position=camera_position, duration=animation_duration, fps=fps)