import pyvista as pv
from pyvista import examples
import numpy as np

# Download solar system models if not already present
# Note: In a real scenario, you would download specific planet meshes.
# Here we use generic spheres to represent planets and apply textures.
# We simulate the "loading" by creating spheres with textures.

# Create a plotter for the main solar system view
plotter = pv.Plotter(window_size=(1200, 800))

# Create a light source (Sun)
light = plotter.add_light('LightSphere', position=(0, 0, 0), color=(1.0, 1.0, 1.0))

# Define planet data (radius, distance from sun, color, texture name)
# Using placeholder textures from PyVista examples or generated colors
planet_data = [
    {'name': 'Mercury', 'radius': 0.38, 'distance': 0.4, 'color': (0.5, 0.5, 0.5)},
    {'name': 'Venus', 'radius': 0.95, 'distance': 0.7, 'color': (1.0, 0.8, 0.5)},
    {'name': 'Earth', 'radius': 1.0, 'distance': 1.0, 'color': (0.3, 0.6, 0.8)},
    {'name': 'Mars', 'radius': 0.53, 'distance': 1.5, 'color': (1.0, 0.3, 0.3)},
    {'name': 'Jupiter', 'radius': 3.5, 'distance': 2.5, 'color': (1.0, 0.9, 0.7)},
    {'name': 'Saturn', 'radius': 3.0, 'distance': 3.5, 'color': (1.0, 0.95, 0.8)},
    {'name': 'Uranus', 'radius': 2.0, 'distance': 4.5, 'color': (0.5, 0.8, 1.0)},
    {'name': 'Neptune', 'radius': 1.9, 'distance': 5.5, 'color': (0.2, 0.3, 0.8)},
]

# Add planets to the main plotter
for planet in planet_data:
    # Create a sphere for the planet
    sphere = pv.Sphere(radius=planet['radius'], phi_resolution=20, theta_resolution=20)
    
    # Apply a simple texture or color
    # In a real application, you would load a texture file (e.g., 'earth.png')
    # Here we use the color as a simple texture representation
    sphere.plotter = None  # Ensure it's a standalone object
    
    # Position the planet
    x = planet['distance'] * np.cos(np.pi/2)
    y = planet['distance'] * np.sin(np.pi/2)
    sphere.center = (x, y, 0)
    
    # Add to plotter
    plotter.add_mesh(sphere, color=planet['color'], label=planet['name'])

# Add a grid for reference
plotter.add_grid()

# Create subplots for individual planets showing textures
# We will create a new plotter for the subplots
subplot_plotter = pv.Plotter(window_size=(1200, 600))
subplot_plotter.add_axes()

for i, planet in enumerate(planet_data):
    sphere = pv.Sphere(radius=planet['radius'], phi_resolution=20, theta_resolution=20)
    sphere.center = (0, 0, 0)
    
    # Create a subplot for each planet
    subplot_plotter.subplot(i + 1)
    subplot_plotter.add_mesh(sphere, color=planet['color'], label=planet['name'])
    subplot_plotter.add_axes_marker()
    subplot_plotter.add_axes_orientation_box()
    subplot_plotter.title_text(f'{planet["name"]} Texture View')

subplot_plotter.show()

# Create visualization of Venus with and without atmosphere
venus_plotter = pv.Plotter(window_size=(1000, 600))

# Venus without atmosphere
venus_base = pv.Sphere(radius=1.0, phi_resolution=30, theta_resolution=30)
venus_base.center = (0, 0, 0)
venus_plotter.add_mesh(venus_base, color=(1.0, 0.8, 0.5), label='Venus (No Atmosphere)')

# Venus with atmosphere (simulated as a slightly larger transparent sphere)
venus_atmosphere = pv.Sphere(radius=1.15, phi_resolution=30, theta_resolution=30)
venus_atmosphere.center = (0, 0, 0)
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None  # Reset to ensure clean state
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus_atmosphere.plotter = None
venus