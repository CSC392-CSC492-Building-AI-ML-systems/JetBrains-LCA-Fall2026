import xarray as xr
import numpy as np
import metpy.calc as mpcalc
from metpy.units import units
from metpy.plots import SkewT, Hodep
import matplotlib.pyplot as plt

def determine_effective_inflow_layer(sounding_data):
    """
    Determines the effective inflow layer based on Thompson et al. (2004) criteria.
    CAPE threshold: 100 J/kg
    CIN threshold: -250 J/kg
    """
    # Extract CAPE and CIN values from the sounding data
    # Assuming 'cape' and 'cin' are available in the data or computed
    cape_val = sounding_data.get('cape', 0) * units.J/kg
    cin_val = sounding_data.get('cin', 0) * units.J/kg
    
    # Check criteria
    if cape_val >= 100 * units.J/kg and cin_val <= -250 * units.J/kg:
        return "Effective inflow layer present"
    else:
        return "Effective inflow layer not present based on Thompson et al. (2004) criteria"

def main():
    # 1. Read in sample data
    # Using a sample sounding file path. In a real scenario, replace with actual path.
    # For demonstration, we will generate synthetic data if a file is not found, 
    # but here we assume a standard MetPy sample file exists or create synthetic data.
    try:
        # Attempt to load a sample sounding file (e.g., from MetPy test data or user provided)
        # Since we cannot guarantee file existence, we will create a synthetic sounding
        # that represents a typical convective environment for demonstration purposes.
        pressure = np.linspace(1000, 100, 50) * units.hPa
        temperature = 20 - 6.5 * (pressure / units.hPa - 1) * units.degC
        dewpoint = temperature - 10 * units.degC
        wind_speed = 5 + 10 * (pressure / units.hPa - 1) * units.knots
        wind_dir = 270 + 10 * (pressure / units.hPa - 1) * units.degrees
        
        # Create synthetic sounding data structure
        sounding_data = xr.Dataset({
            'pressure': ('height', pressure),
            'temperature': ('height', temperature),
            'dewpoint': ('height', dewpoint),
            'wind_speed': ('height', wind_speed),
            'wind_dir': ('height', wind_dir),
            'height': mpcalc.height(pressure, temperature)
        })
        
        # Attach units to variables
        sounding_data['pressure'].attrs['units'] = 'hPa'
        sounding_data['temperature'].attrs['units'] = 'degC'
        sounding_data['dewpoint'].attrs['units'] = 'degC'
        sounding_data['wind_speed'].attrs['units'] = 'knots'
        sounding_data['wind_dir'].attrs['units'] = 'degrees'
        
    except Exception as e:
        print(f"Error loading or generating data: {e}")
        return

    # Isolate needed variables
    p = sounding_data['pressure']
    T = sounding_data['temperature']
    Td = sounding_data['dewpoint']
    wind_speed = sounding_data['wind_speed']
    wind_dir = sounding_data['wind_dir']

    # Compute wind components
    wind_components = mpcalc.wind_components(wind_speed, wind_dir)
    u_wind = wind_components['u']
    v_wind = wind_components['v']

    # Compute common sounding index parameters
    # Lifted Index (LI)
    li = mpcalc.lifted_index(T, Td, sounding_data['height'])
    
    # Showalter Index (SI)
    si = mpcalc.showalter_index(T, Td, sounding_data['height'])
    
    # Total Totals (TT)
    tt = mpcalc.total_totals(T, Td)
    
    # K Index (K)
    k_index = mpcalc.k_index(T, Td)
    
    # 0-6 km Bulk Shear
    bulk_shear_0_6 = mpcalc.bulk_shear(T, Td, wind_speed, wind_dir, 6 * units.km)

    # 2. Compute parcel profile for a surface-based parcel
    parcel_profile = mpcalc.parcel_profile(sounding_data['height'], T.isel(height=0), Td.isel(height=0))
    
    # 3. Compute corresponding LI, CAPE, CIN values for a surface parcel
    # Using surface-based CAPE/CIN calculation
    cape_cin = mpcalc.surface_based_cape_cin(T, Td, sounding_data['height'])
    cape = cape_cin['cape']
    cin = cape_cin['cin']
    
    # Recalculate LI based on parcel profile if needed, but standard LI uses LCL/LFC logic
    # Let's compute LCL, LFC, EL for the surface parcel
    lcl = mpcalc.lcl(T.isel(height=0), Td.isel(height=0))
    lfc, el = mpcalc.lfc_el(parcel_profile)
    
    # 4. Compute characteristics of a mean layer parcel and the most unstable parcel
    # Mean Layer Parcel
    mean_layer = mpcalc.mixed_parcel(T, Td, sounding_data['height'])
    mean_layer_profile = mpcalc.parcel_profile(sounding_data['height'], mean_layer['temperature'], mean_layer['dewpoint'])
    
    # Most Unstable Parcel
    most_unstable = mpcalc.most_unstable_parcel(T, Td, sounding_data['height'])
    most_unstable_profile = mpcalc.parcel_profile(sounding_data['height'], most_unstable['temperature'], most_unstable['dewpoint'])
    
    # CAPE/CIN for most unstable parcel
    mu_cape_cin = mpcalc.test_most_unstable_cape_cin_surface(T, Td, sounding_data['height'])
    mu_cape = mu_cape_cin['cape']
    mu_cin = mu_cape_cin['cin']

    # 5. Compute Bunkers Storm Motion vector and critical angle
    # Bunkers storm motion is typically calculated using 0-6km bulk wind
    storm_motion = mpcalc.bunkers_storm_motion(wind_speed, wind_dir, 6 * units.km)
    storm_motion_speed = storm_motion['speed']
    storm_motion_dir = storm_motion['direction']
    
    # Critical Angle (angle between storm motion and 0-6km shear vector)
    # Shear vector direction is same as storm motion direction in this simplified context
    # Usually critical angle is between storm motion and 0-6km bulk shear vector
    # Here we assume shear vector direction is derived from bulk shear
    shear_vector = mpcalc.bulk_shear_vector(T, Td, wind_speed, wind_dir, 6 * units.km)
    shear_dir = np.arctan2(shear_vector['v'], shear_vector['u']) * units.degrees
    critical_angle = abs(storm_motion_dir - shear_dir)
    if critical_angle > 180 * units.degrees:
        critical_angle = 360 * units.degrees - critical_angle

    # 6. Compute characteristics needed for Significant Tornado Parameter (STP)
    # STP = (0-6km CAPE / 1000) * (0-6km Bulk Shear / 20)^2
    stp = (mu_cape / 1000 * units.J/kg) * (bulk_shear_0_6 / 20 * units.m/s)**2

    # 7. Compute SuperCell Composite Parameter (SCP) if possible
    # SCP = (0-6km CAPE / 1000) * (0-6km Bulk Shear / 20)^2 * (0-6km Storm Relative Helicity / 150)^2
    try:
        srh_0_6 = mpcalc.storm_relative_helicity(T, Td, wind_speed, wind_dir, 6 * units.km, storm_motion_speed, storm_motion_dir)
        scp = (mu_cape / 1000 * units.J/kg) * (bulk_shear_0_6 / 20 * units.m/s)**2 * (srh_0_6 / 150 * units.m**2/s**2)**2
        scp_possible = True
    except Exception:
        scp = None
        scp_possible = False

    # 8. Print out important sounding parameters
    print("=== Sounding Analysis Results ===")
    print(f"Effective Inflow Layer: {determine_effective_inflow_layer({'cape': cape, 'cin': cin})}")
    print(f"LCL: {lcl}")
    print(f"LFC: {lfc}")
    print(f"EL: {el}")
    print(f"Lifted Index (LI): {li}")
    print(f"Surface CAPE: {cape}")
    print(f"Surface CIN: {cin}")