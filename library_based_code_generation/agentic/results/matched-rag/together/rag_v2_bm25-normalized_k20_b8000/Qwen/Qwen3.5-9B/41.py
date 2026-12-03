import metpy
import metpy.calc as mpcalc
import numpy as np
import matplotlib.pyplot as plt
from metpy.units import units

# Load sample data
data = metpy.sample.load_soundings()

# Clean data by dropping rows with NaN values in specific columns
clean_data = data.dropna(subset=['pressure', 'temperature', 'dewpoint'])

# Assign units to the data
clean_data['pressure'] = clean_data['pressure'] * units.hPa
clean_data['temperature'] = clean_data['temperature'] * units.degC
clean_data['dewpoint'] = clean_data['dewpoint'] * units.degC

# Create a new figure with a specific aspect ratio
fig = plt.figure(figsize=(10, 12))
ax = fig.add_subplot(1, 1, 1, projection='polar')

# Plot the data using normal plotting functions
ax.plot(clean_data['pressure'], clean_data['temperature'], label='Temperature')
ax.plot(clean_data['pressure'], clean_data['dewpoint'], label='Dewpoint')

# Set custom labels for the x and y axes
ax.set_xlabel('Pressure (hPa)')
ax.set_ylabel('Temperature (degC)')

# Calculate the lifted condensation level (LCL)
lcl = mpcalc.lcl(clean_data['temperature'], clean_data['dewpoint'])
lcl_pressure = lcl[:, 0]
lcl_temp = lcl[:, 1]

# Plot LCL as a black dot
ax.plot(lcl_pressure, lcl_temp, 'ko', label='LCL')

# Calculate the full parcel profile and add it to the plot as a black line
parcel = mpcalc.parcel_profile(clean_data['pressure'], clean_data['temperature'][0], clean_data['dewpoint'][0])
ax.plot(clean_data['pressure'], parcel, 'k-', label='Parcel Profile')

# Shade areas of Convective Available Potential Energy (CAPE) and Convective Inhibition (CIN)
capecin = mpcalc.capecin(clean_data['pressure'], clean_data['temperature'], clean_data['dewpoint'])
capecin_data = capecin.magnitude
capecin_units = capecin.units

# Identify CAPE and CIN regions
cape_mask = capecin_data > 0
cin_mask = capecin_data < 0

# Shade CAPE region
ax.fill_between(clean_data['pressure'], parcel, clean_data['temperature'], where=cape_mask, interpolate=True, color='green', alpha=0.2, label='CAPE')

# Shade CIN region
ax.fill_between(clean_data['pressure'], parcel, clean_data['temperature'], where=cin_mask, interpolate=True, color='red', alpha=0.2, label='CIN')

# Add special lines to the plot (e.g., dry adiabats and moist adiabats)
metpy.calc.plot_dry_adiabats(ax, clean_data['pressure'])
metpy.calc.plot_moist_adiabats(ax, clean_data['pressure'])

# Display the plot
plt.legend()
plt.show()