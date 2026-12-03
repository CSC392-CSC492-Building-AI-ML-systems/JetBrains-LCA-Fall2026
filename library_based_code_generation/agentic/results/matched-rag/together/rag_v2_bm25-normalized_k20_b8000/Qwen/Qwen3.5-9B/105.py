import pyvista as pv
import numpy as np

# Create a plotter
plotter = pv.Plotter()

# 1. Supertoroid
supertoroid = pv.Supertoroid()
plotter.add_mesh(supertoroid, color='lightblue')

# 2. Ellipsoid
ellipsoid = pv.Ellipsoid()
plotter.add_mesh(ellipsoid, color='lightblue')

# 3. Partial Parametric Ellipsoid
partial_ellipsoid = pv.ParametricEllipsoid()
# Define a specific plotting direction (e.g., along the x-axis)
partial_ellipsoid.plot(direction='x')

# 4. Pseudosphere
pseudosphere = pv.Pseudosphere()
plotter.add_mesh(pseudosphere, color='lightblue')

# 5. Bohemian Dome
bohemian_dome = pv.BohemianDome()
plotter.add_mesh(bohemian_dome, color='lightblue')

# 6. Bour
bour = pv.Bour()
plotter.add_mesh(bour, color='lightblue')

# 7. Boy's Surface
boys_surface = pv.BoysSurface()
plotter.add_mesh(boys_surface, color='lightblue')

# 8. Catalan Minimal
catalan_minimal = pv.CatalanMinimal()
plotter.add_mesh(catalan_minimal, color='lightblue')

# 9. Conic Spiral
conic_spiral = pv.ConicSpiral()
plotter.add_mesh(conic_spiral, color='lightblue')

# 10. Cross Cap
cross_cap = pv.CrossCap()
plotter.add_mesh(cross_cap, color='lightblue')

# 11. Dini
dini = pv.Dini()
plotter.add_mesh(dini, color='lightblue')

# 12. Enneper (with position "yz")
enneper = pv.ParametricEnneper()
enneper.plot(position='yz')

# 13. Figure-8 Klein
figure8_klein = pv.Figure8Klein()
plotter.add_mesh(figure8_klein, color='lightblue')

# 14. Henneberg
henneberg = pv.Henneberg()
plotter.add_mesh(henneberg, color='lightblue')

# 15. Klein
klein = pv.Klein()
plotter.add_mesh(klein, color='lightblue')

# 16. Kuen
kuen = pv.Kuen()
plotter.add_mesh(kuen, color='lightblue')

# 17. Mobius
mobius = pv.Mobius()
plotter.add_mesh(mobius, color='lightblue')

# 18. Plucker Conoid
plucker_conoid = pv.PluckerConoid()
plotter.add_mesh(plucker_conoid, color='lightblue')

# 19. Random Hills
random_hills = pv.RandomHills()
plotter.add_mesh(random_hills, color='lightblue')

# 20. Roman
roman = pv.Roman()
plotter.add_mesh(roman, color='lightblue')

# 21. Super Ellipsoid
super_ellipsoid = pv.ParametricSuperEllipsoid()
plotter.add_mesh(super_ellipsoid, color='lightblue')

# 22. Torus
torus = pv.Torus()
plotter.add_mesh(torus, color='lightblue')

# 23. Circular Arc
# Define specific points and center
center = np.array([0.0, 0.0, 0.0])
start_point = np.array([1.0, 0.0, 0.0])
end_point = np.array([0.0, 1.0, 0.0])
circular_arc = pv.CircularArc(center, start_point, end_point)
plotter.add_mesh(circular_arc, color='lightblue')

# 24. Extruded Half Arc
# Define specific points and center
center_arc = np.array([0.0, 0.0, 0.0])
start_point_arc = np.array([1.0, 0.0, 0.0])
end_point_arc = np.array([0.0, 1.0, 0.0])
half_arc = pv.CircularArc(center_arc, start_point_arc, end_point_arc)
# Extrude in z direction
extruded_half_arc = half_arc.extrude(1.0, direction='z')
# Show edges
extruded_half_arc.plot_edges_on()
plotter.add_mesh(extruded_half_arc, color='lightblue')

# Show the plot
plotter.show()