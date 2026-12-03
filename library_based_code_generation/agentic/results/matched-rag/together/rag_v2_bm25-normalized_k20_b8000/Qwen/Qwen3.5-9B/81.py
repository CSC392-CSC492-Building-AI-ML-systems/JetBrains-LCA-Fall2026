import xarray as xr
import numpy as np
import metpy.calc as mpcalc
from metpy.units import units
from metpy.plots import SkewT, Hodep
import matplotlib.pyplot as plt

def determine_effective_inflow_layer(sounding):
    """
    Determines the effective inflow layer based on Thompson et al. (2004) criteria.
    CAPE threshold: 100 J/kg
    CIN threshold: -250 J/kg
    """
    # Extract CAPE and CIN from the sounding
    # Assuming 'cape' and 'cin' are available in the sounding data or computed
    cape = sounding['cape'].data * units.J/kg
    cin = sounding['cin'].data * units.J/kg
    
    # Check criteria
    if cape >= 100 * units.J/kg and cin <= -250 * units.J/kg:
        return "Effective inflow layer present"
    else:
        return "Effective inflow layer not met"

def main():
    # Load sample sounding data (using a built-in MetPy example file path if available, 
    # otherwise creating a synthetic sounding for demonstration)
    try:
        # Attempt to load a standard MetPy test file
        sounding = xr.open_dataset('https://raw.githubusercontent.com/Unidata/MetPy/main/metpy/tests/data/sounding.nc')
    except Exception:
        # Create a synthetic sounding if the file is not available
        print("Using synthetic sounding data for demonstration.")
        pressure = np.linspace(1000, 100, 50) * units.hPa
        temperature = 20 - 6.5 * (pressure / units.hPa - 1) * units.degC
        dewpoint = temperature - 10 * units.degC
        wind_speed = 10 + 5 * (pressure / units.hPa - 1) * units.knots
        wind_dir = 270 + 10 * (pressure / units.hPa - 1) * units.degrees
        
        sounding = xr.Dataset({
            'pressure': (('lev',), pressure),
            'temperature': (('lev',), temperature),
            'dewpoint': (('lev',), dewpoint),
            'wind_speed': (('lev',), wind_speed),
            'wind_dir': (('lev',), wind_dir)
        })
    
    # Isolate needed variables and attach units
    pressure = sounding['pressure']
    temperature = sounding['temperature']
    dewpoint = sounding['dewpoint']
    wind_speed = sounding['wind_speed']
    wind_dir = sounding['wind_dir']
    
    # Compute wind components
    u, v = mpcalc.wind_components(wind_speed, wind_dir)
    
    # Compute common sounding index parameters
    li = mpcalc.lifted_index(temperature, dewpoint, pressure)
    capecin = mpcalc.surface_based_cape_cin(temperature, dewpoint, pressure, u, v)
    cape = capecin[0]
    cin = capecin[1]
    
    # Compute parcel profile for a surface-based parcel
    parcel_profile = mpcalc.parcel_profile(pressure, temperature.values[0] * units.degC, dewpoint.values[0] * units.degC)
    
    # Determine LCL, LFC, and EL for the surface parcel
    lcl = mpcalc.lcl(temperature.values[0] * units.degC, dewpoint.values[0] * units.degC)
    lfc, el = mpcalc.lfc_el(parcel_profile, temperature.values[0] * units.degC, dewpoint.values[0] * units.degC)
    
    # Compute characteristics of a mean layer parcel and the most unstable parcel
    # Assuming a mixed layer depth (e.g., from surface to 850 hPa)
    mixed_layer_depth = 850 * units.hPa
    mixed_parcel = mpcalc.mixed_parcel(pressure, temperature, dewpoint, mixed_layer_depth)
    
    # Most unstable parcel
    most_unstable = mpcalc.most_unstable_parcel(pressure, temperature, dewpoint)
    
    # Compute Bunkers Storm Motion vector and critical angle
    # Bunkers storm motion is typically calculated from 0-6km winds
    storm_motion = mpcalc.bunkers_storm_motion(pressure, u, v)
    
    # Calculate critical angle (angle between storm motion and shear vector)
    # Simplified calculation: angle between storm motion and mean shear
    mean_shear = mpcalc.mean_shear(pressure, u, v, 6 * units.km)
    critical_angle = mpcalc.angle_between(storm_motion, mean_shear)
    
    # Compute characteristics needed for Significant Tornado Parameter (STP)
    # STP = (0.6 * CAPE^0.5) / (0.1 * SRH^0.5) - 1
    # Calculate SRH (Storm Relative Helicity)
    srh = mpcalc.storm_relative_helicity(pressure, u, v, storm_motion)
    stp = (0.6 * np.sqrt(cape)) / (0.1 * np.sqrt(srh)) - 1
    
    # Compute Supercell Composite Parameter (SCP) if possible
    # SCP = (0.1 * SRH^0.5) / (0.6 * CAPE^0.5)
    try:
        scp = (0.1 * np.sqrt(srh)) / (0.6 * np.sqrt(cape))
        scp_available = True
    except ZeroDivisionError:
        scp = np.nan
        scp_available = False
    
    # Print out important sounding parameters
    print(f"Effective Inflow Layer: {determine_effective_inflow_layer(sounding)}")
    print(f"Lifted Index (LI): {li.values[0]:.2f}")
    print(f"CAPE: {cape:.2f} J/kg")
    print(f"CIN: {cin:.2f} J/kg")
    print(f"LCL: {lcl}")
    print(f"LFC: {lfc}")
    print(f"EL: {el}")
    print(f"Storm Motion: {storm_motion}")
    print(f"Critical Angle: {critical_angle}")
    print(f"Significant Tornado Parameter (STP): {stp:.2f}")
    if scp_available:
        print(f"Supercell Composite Parameter (SCP): {scp:.2f}")
    else:
        print("Supercell Composite Parameter (SCP): Not calculable due to division by zero")

if __name__ == "__main__":
    main()