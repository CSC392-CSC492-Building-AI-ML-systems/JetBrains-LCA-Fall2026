import pyvista as pv
from pyvista import examples
import numpy as np

# Helper function to download planet textures
def get_planet_texture(name):
    try:
        # Try to load from built-in examples first
        if name == 'earth':
            return examples.download_earth()
        elif name == 'mars':
            return examples.download_mars()
        elif name == 'jupiter':
            return examples.download_jupiter()
        elif name == 'saturn':
            return examples.download_saturn()
        elif name == 'venus':
            return examples.download_venus()
        elif name == 'mercury':
            return examples.download_mercury()
        elif name == 'neptune':
            return examples.download_neptune()
        elif name == 'uranus':
            return examples.download_uranus()
        else:
            return None
    except Exception:
        return None

# Helper function to create a sphere with texture
def create_textured_sphere(radius, texture_path, name):
    sphere = pv.Sphere(radius=radius, phi_resolution=50, theta_resolution=50)
    if texture_path:
        sphere.add_texture(texture_path)
    sphere.name = name
    return sphere

# Helper function to create a light source
def create_light_source(position, color=(1.0, 1.0, 1.0)):
    light = pv.Light(position=position, color=color, intensity=10.0)
    return light

# Helper function to create a subplot for individual planets
def create_planet_subplot(planet_name, texture_path, radius=1.0):
    fig = pv.Plotter(off_screen=True)
    sphere = create_textured_sphere(radius, texture_path, planet_name)
    fig.add_mesh(sphere, show_edges=False)
    fig.add_title(f"{planet_name.capitalize()} Texture")
    fig.show()

# Helper function to create Venus with and without atmosphere
def create_venus_atmosphere_demo():
    fig = pv.Plotter()
    
    # Base Venus
    venus_base = create_textured_sphere(1.0, examples.download_venus(), 'venus_base')
    fig.add_mesh(venus_base, color='orange', opacity=0.8)
    
    # Atmosphere (simulated as a larger, semi-transparent sphere)
    venus_atmosphere = pv.Sphere(radius=1.2, phi_resolution=50, theta_resolution=50)
    fig.add_mesh(venus_atmosphere, color='cyan', opacity=0.3, line_width=0)
    
    fig.add_title("Venus: Base vs Atmosphere")
    fig.add_legend(['Venus Base', 'Atmosphere'])
    fig.show()

# Main Solar System Visualization
def main():
    # Define planet data: name, radius (relative), distance from sun (relative)
    planets_data = [
        ('mercury', 0.38, 0.4),
        ('venus', 0.95, 0.7),
        ('earth', 1.0, 1.0),
        ('mars', 0.53, 1.5),
        ('jupiter', 11.2, 3.0),
        ('saturn', 9.45, 4.5),
        ('uranus', 4.0, 6.0),
        ('neptune', 3.88, 7.0)
    ]
    
    # Create the main plotter
    plotter = pv.Plotter(window_size=(1200, 800))
    
    # Add background
    plotter.background_color = (0.05, 0.05, 0.1)
    
    # Add grid
    plotter.add_grid()
    
    # Add light source (Sun)
    sun_light = create_light_source(position=(0, 0, 0), color=(1.0, 1.0, 0.9))
    plotter.add_light(sun_light)
    
    # Add Sun (simple sphere)
    sun = pv.Sphere(radius=1.5, phi_resolution=50, theta_resolution=50)
    plotter.add_mesh(sun, color='yellow', opacity=0.9, label='Sun')
    
    # Add planets
    for name, radius, distance in planets_data:
        texture = get_planet_texture(name)
        planet = create_textured_sphere(radius, texture, name)
        
        # Position planet in a circle around the sun
        angle = np.linspace(0, 2 * np.pi, len(planets_data))[list(planets_data).index((name, radius, distance))]
        x = distance * np.cos(angle)
        z = distance * np.sin(angle)
        y = 0
        
        planet.position = [x, y, z]
        plotter.add_mesh(planet, label=name.capitalize())
    
    # Add camera position
    plotter.camera_position = 'xy'
    
    # Add title
    plotter.add_title("Solar System 3D Visualization")
    
    # Show main plot
    plotter.show()
    
    # Create subplots for individual planets
    print("Creating individual planet texture subplots...")
    for name, radius, distance in planets_data:
        texture = get_planet_texture(name)
        if texture:
            create_planet_subplot(name, texture, radius)
    
    # Create Venus atmosphere demo
    print("Creating Venus atmosphere visualization...")
    create_venus_atmosphere_demo()

if __name__ == "__main__":
    main()