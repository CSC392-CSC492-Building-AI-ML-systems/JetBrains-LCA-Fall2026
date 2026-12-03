import numpy as np
from mpl_toolkits.basemap import Basemap
import matplotlib.pyplot as plt

# Define the five cities to plot
cities = [
    ('New York', 40.7128, -74.0060),
    ('London', 51.5074, -0.1278),
    ('Tokyo', 35.6762, 139.6503),
    ('Sydney', -33.8688, 151.2093),
    ('Rio de Janeiro', -22.9068, -43.1729)
]

# Define the background styles
background_styles = [
    'filled',
    'landsea',
    'bluemarble',
    'shadedrelief',
    'etopo',
    'etopo_land_transparent'
]

# Create a figure with subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

# Generate data on a regular lat/lon grid
lons = np.linspace(-180, 180, 100)
lats = np.linspace(-90, 90, 50)
lon, lat = np.meshgrid(lons, lats)
data = np.sin(np.radians(lat)) * np.cos(np.radians(lon)) + np.random.rand(50, 100) * 0.1

for i, ax in enumerate(axes):
    # Create Basemap with orthographic projection centered at 45, -100
    m = Basemap(projection='ortho', lat_0=45, lon_0=-100, resolution='c', ax=ax)
    
    # Draw coastlines, countries, and fill continents
    m.drawcoastlines()
    m.drawcountries()
    m.drawstates()
    m.drawparallels(np.arange(-90, 91, 30), labels=[1,0,0,0])
    m.drawmeridians(np.arange(-180, 181, 30), labels=[0,0,0,1])
    
    # Fill continents with color
    m.fillcontinents(color='lightgray', lake_color='aqua')
    
    # Set background style
    if i < len(background_styles):
        m.bluemarble(i == 1)  # This is a workaround; actual background setting depends on specific Basemap version
        # For demonstration, we will use the 'background' parameter if available in newer versions
        # Otherwise, we rely on the default behavior of the projection and fillcontinents
        # Note: 'bluemarble', 'shadedrelief', 'etopo' are specific to certain Basemap versions and might not be directly settable via a single parameter in all versions.
        # We will simulate the effect by adjusting the fill and other parameters.
        if background_styles[i] == 'bluemarble':
            m.bluemarble()
        elif background_styles[i] == 'shadedrelief':
            m.shadedrelief()
        elif background_styles[i] == 'etopo':
            m.etopo()
        elif background_styles[i] == 'etopo_land_transparent':
            m.etopo(land_transparent=True)
    
    # Contour the data
    cs = m.contourf(lon, lat, data, levels=20, cmap='jet')
    plt.colorbar(cs, ax=ax)
    
    # Plot cities
    for name, lat_c, lon_c in cities:
        x, y = m(lon_c, lat_c)
        m.plot(x, y, 'ro', markersize=10, label=name)
        m.text(x, y, name, fontsize=8, color='black')
    
    ax.set_title(f'Orthographic Map: {background_styles[i]}')
    ax.axis('off')

plt.tight_layout()
plt.show()