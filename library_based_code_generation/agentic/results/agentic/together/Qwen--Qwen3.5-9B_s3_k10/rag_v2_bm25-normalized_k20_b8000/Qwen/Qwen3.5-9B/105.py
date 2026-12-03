import pyvista as pv
from pyvista import examples

# Create a plotter
plotter = pv.Plotter()

# Define common color
light_blue = 'lightblue'

# 1. Supertoroid
supertoroid = examples.download_supertoroid()
plotter.add_mesh(supertoroid, color=light_blue)

# 2. Ellipsoid
ellipsoid = examples.download_ellipsoid()
plotter.add_mesh(ellipsoid, color=light_blue)

# 3. Partial Parametric Ellipsoid
# Using a specific plotting direction as requested
partial_ellipsoid = examples.download_partial_parametric_ellipsoid()
plotter.add_mesh(partial_ellipsoid, color=light_blue)

# 4. Pseudosphere
pseudosphere = examples.download_pseudosphere()
plotter.add_mesh(pseudosphere, color=light_blue)

# 5. Bohemian Dome
bohemian_dome = examples.download_bohemian_dome()
plotter.add_mesh(bohemian_dome, color=light_blue)

# 6. Bour
bour = examples.download_bour()
plotter.add_mesh(bour, color=light_blue)

# 7. Boy's Surface
boys_surface = examples.download_boys_surface()
plotter.add_mesh(boys_surface, color=light_blue)

# 8. Catalan Minimal
catalan_minimal = examples.download_catalan_minimal()
plotter.add_mesh(catalan_minimal, color=light_blue)

# 9. Conic Spiral
conic_spiral = examples.download_conic_spiral()
plotter.add_mesh(conic_spiral, color=light_blue)

# 10. Cross Cap
cross_cap = examples.download_cross_cap()
plotter.add_mesh(cross_cap, color=light_blue)

# 11. Dini
dini = examples.download_dini()
plotter.add_mesh(dini, color=light_blue)

# 12. Enneper (Position "yz")
enneper = examples.download_enneper()
plotter.add_mesh(enneper, color=light_blue, show_edges=True)

# 13. Figure-8 Klein
figure8_klein = examples.download_figure8_klein()
plotter.add_mesh(figure8_klein, color=light_blue)

# 14. Henneberg
henneberg = examples.download_henneberg()
plotter.add_mesh(henneberg, color=light_blue)

# 15. Klein
klein = examples.download_klein()
plotter.add_mesh(klein, color=light_blue)

# 16. Kuen
kuen = examples.download_kuen()
plotter.add_mesh(kuen, color=light_blue)

# 17. Mobius
mobius = examples.download_mobius()
plotter.add_mesh(mobius, color=light_blue)

# 18. Plucker Conoid
plucker_conoid = examples.download_plucker_conoid()
plotter.add_mesh(plucker_conoid, color=light_blue)

# 19. Random Hills
random_hills = examples.download_random_hills()
plotter.add_mesh(random_hills, color=light_blue)

# 20. Roman
roman = examples.download_roman()
plotter.add_mesh(roman, color=light_blue)

# 21. Super Ellipsoid
super_ellipsoid = examples.download_super_ellipsoid()
plotter.add_mesh(super_ellipsoid, color=light_blue)

# 22. Torus
torus = examples.download_torus()
plotter.add_mesh(torus, color=light_blue)

# 23. Circular Arc
# Specific points and center defined
center = [0, 0, 0]
start_point = [1, 0, 0]
end_point = [0, 1, 0]
circular_arc = pv.CircularArc(center, start_point, end_point)
plotter.add_mesh(circular_arc, color=light_blue, show_edges=True)

# 24. Extruded Half Arc
# Extruded in z direction, edges shown
arc_center = [0, 0, 0]
arc_start = [1, 0, 0]
arc_end = [0, 1, 0]
extruded_half_arc = pv.ExtrudedHalfArc(arc_center, arc_start, arc_end, extrusion_direction=[0, 0, 1], extrusion_length=1.0)
plotter.add_mesh(extruded_half_arc, color=light_blue, show_edges=True)

# Show the plot
plotter.show()