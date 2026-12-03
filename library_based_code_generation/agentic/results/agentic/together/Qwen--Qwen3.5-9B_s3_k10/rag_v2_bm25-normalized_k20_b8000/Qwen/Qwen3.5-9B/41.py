import metpy
import metpy.calc as mpcalc
import numpy as np
import matplotlib.pyplot as plt
from metpy.units import units
from metpy.plots import SkewX, CAPE_CIN, LCL, LFC, EL, ParcelProfile

# Load sample data
data = metpy.sample.load_soundings()

# Clean data by dropping rows with NaN values in specific columns
clean_data = data.dropna(subset=['pressure', 'temperature', 'dewpoint'])

# Assign units to the data
clean_data['pressure'] = clean_data['pressure'] * units.hPa
clean_data['temperature'] = clean_data['temperature'] * units.degC
clean_data['dewpoint'] = clean_data['dewpoint'] * units.degC

# Create a new figure with a specific aspect ratio
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(1, 1, 1, projection='skew-x')

# Plot the data using normal plotting functions
ax.plot(clean_data['pressure'], clean_data['temperature'], 'r-', label='Observed Temperature')
ax.plot(clean_data['pressure'], clean_data['dewpoint'], 'b--', label='Observed Dewpoint')

# Set custom labels for the x and y axes
ax.set_xlabel('Pressure (hPa)')
ax.set_ylabel('Temperature (degC)')

# Calculate the lifted condensation level (LCL)
lcl_pressure, lcl_temperature = mpcalc.lcl(clean_data['temperature'].values * units.degC,
                                           clean_data['dewpoint'].values * units.degC)

# Plot LCL as a black dot
ax.plot(lcl_pressure, lcl_temperature, 'ko', label='LCL')

# Calculate the full parcel profile and add it to the plot as a black line
parcel = mpcalc.Parcels(clean_data['temperature'].values[0] * units.degC,
                        clean_data['dewpoint'].values[0] * units.degC,
                        clean_data['pressure'].values[0] * units.hPa)
parcel_profile = parcel.profile()
ax.plot(parcel_profile['pressure'], parcel_profile['temperature'], 'k-', label='Parcel Profile')

# Shade areas of Convective Available Potential Energy (CAPE) and Convective Inhibition (CIN)
cape_cin = mpcalc.cape_cin(clean_data['temperature'].values * units.degC,
                           clean_data['dewpoint'].values * units.degC,
                           clean_data['pressure'].values * units.hPa)
ax.shade(cave_cin['cape'], facecolor='green', alpha=0.25)
ax.shade(cave_cin['cin'], facecolor='red', alpha=0.25)

# Add special lines to the plot
ax.plot_metar(clean_data['pressure'].values, clean_data['temperature'].values, clean_data['dewpoint'].values)

# Display the plot
plt.legend()
plt.show()