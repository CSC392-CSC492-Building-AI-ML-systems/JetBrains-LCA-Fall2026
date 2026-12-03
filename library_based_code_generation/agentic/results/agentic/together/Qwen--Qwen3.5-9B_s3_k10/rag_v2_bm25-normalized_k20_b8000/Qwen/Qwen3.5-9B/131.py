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

# Create a figure with subplots for each background style
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

# Generate data on a regular lat/lon grid
lats = np.linspace(-90, 90, 180)
lons = np.linspace(-180, 180, 360)
lat, lon = np.meshgrid(lats, lons)
data = np.sin(np.radians(lat)) * np.cos(np.radians(lon)) + np.random.rand(180, 360) * 0.1

for i, style in enumerate(background_styles):
    ax = axes[i]
    
    # Create Basemap with orthographic projection centered at 45, -100
    m = Basemap(projection='ortho', lat_0=45, lon_0=-100, resolution='c', ax=ax)
    
    # Draw coastlines, countries, and fill continents
    m.drawcoastlines()
    m.drawcountries()
    m.drawcontinents()
    
    # Draw meridians and parallels every 30 degrees
    m.drawmeridians(np.arange(-180, 180, 30))
    m.drawparallels(np.arange(-90, 90, 30))
    
    # Set the background style
    if style == 'filled':
        m.fillcontinents(color='coral', lake_color='aqua')
    elif style == 'landsea':
        m.drawmapboundary(fill_color='aqua')
        m.fillcontinents(color='coral')
    elif style == 'bluemarble':
        m.fillcontinents(color='coral', lake_color='aqua')
        m.drawcoastlines()
        m.drawcountries()
        m.drawstates()
        m.drawparallels(np.arange(-90, 90, 30), labels=[1,0,0,0])
        m.drawmeridians(np.arange(-180, 180, 30), labels=[0,0,0,1])
    elif style == 'shadedrelief':
        m.shadedrelief()
        m.fillcontinents(color='coral', lake_color='aqua')
    elif style == 'etopo':
        m.etopo()
        m.drawcoastlines()
        m.drawcountries()
    elif style == 'etopo_land_transparent':
        m.etopo()
        m.drawcoastlines()
        m.drawcountries()
        m.fillcontinents(color='none', lake_color='aqua')
    
    # Plot the cities as filled circles with names
    for name, lat, lon in cities:
        x, y = m(lon, lat)
        m.plot(x, y, 'ro', markersize=10, markerfacecolor='red', markeredgecolor='black')
        m.text(x, y, name, fontsize=8, color='black', ha='right')
    
    # Contour the data over the map
    cs = m.contourf(lon, lat, data, levels=20, cmap='jet')
    plt.colorbar(cs, ax=ax, label='Data Value')
    
    ax.set_title(f'Orthographic Map: {style}')
    ax.axis('off')

# Hide any unused subplots
for j in range(len(background_styles), len(axes)):
    axes[j].axis('off')

plt.tight_layout()
plt.show()