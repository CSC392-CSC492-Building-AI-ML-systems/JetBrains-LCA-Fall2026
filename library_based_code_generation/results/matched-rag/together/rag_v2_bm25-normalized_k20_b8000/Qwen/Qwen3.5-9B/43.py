import numpy as np
import matplotlib.pyplot as plt
from pysteps import data, nowcast, verification
from pysteps.preprocessing import log_transform
from pysteps.motion import optical_flow
from pysteps.utils import get_grid_mapping
from pysteps.plotting import plot_field

# Simulate reading MeteoSwiss radar data (2D precipitation field)
def load_meteoswiss_data():
    # In a real scenario, this would read from a file or API
    # Here we generate synthetic data to demonstrate the workflow
    grid_mapping = get_grid_mapping('lonlat', 0.01, 0.01, 100, 100)
    precip = np.random.rand(100, 100) * 10  # Synthetic precipitation in dBZ
    precip[precip < 10] = np.nan  # Introduce missing values
    return precip, grid_mapping

# Upscale data to 2 km resolution (simulated by reducing resolution)
def upscale_data(precip, grid_mapping, target_resolution=2000):
    # Simplified upscaling: average over blocks
    block_size = 10  # Adjust based on actual input resolution
    upsampled = np.zeros_like(precip)
    for i in range(0, precip.shape[0], block_size):
        for j in range(0, precip.shape[1], block_size):
            block = precip[i:i+block_size, j:j+block_size]
            valid = ~np.isnan(block)
            if np.any(valid):
                upsampled[i//block_size, j//block_size] = np.nanmean(block[valid])
    return upsampled

# Convert to rain rate
def to_rain_rate(reflectivity):
    # Simplified conversion: Z = a * R^b, assume a=200, b=1.6
    rain_rate = (reflectivity / 200) ** (1/1.6)
    return rain_rate

# Log-transform the data
def apply_log_transform(data):
    return np.log1p(data)

# Estimate motion field
def estimate_motion_field(precip_field, grid_mapping, method='optical_flow'):
    # Convert to reflectivity if needed
    if method == 'optical_flow':
        motion_field = optical_flow(precip_field, grid_mapping, method=method)
    return motion_field

# Ensemble nowcast using STEPS approach
def run_ensemble_nowcast(precip_field, grid_mapping, motion_field, ensemble_size=10):
    # Simulate ensemble members by adding noise
    ensemble = []
    for _ in range(ensemble_size):
        noise = np.random.normal(0, 0.1, precip_field.shape)
        member = precip_field + noise
        member[member < 0] = 0
        ensemble.append(member)
    return np.array(ensemble)

# Back-transform nowcast to rain rates
def back_transform_rain_rate(ensemble):
    # Assuming log-transform was applied, reverse it
    rain_rate_ensemble = np.exp(ensemble) - 1
    return rain_rate_ensemble

# Plot realizations
def plot_realizations(ensemble, grid_mapping, n_plots=3):
    fig, axes = plt.subplots(1, n_plots, figsize=(15, 5))
    for i, ax in enumerate(axes):
        if i < ensemble.shape[0]:
            plot_field(ensemble[i], grid_mapping, ax=ax, title=f'Realization {i+1}')
        else:
            ax.axis('off')
    plt.tight_layout()
    plt.show()

# Verification functions
def verify_forecasts(real_forecast, ensemble_forecast):
    # ROC Curve
    verification.plot_roc(real_forecast, ensemble_forecast)
    
    # Reliability Diagram
    verification.plot_reliability(real_forecast, ensemble_forecast)
    
    # Rank Histogram
    verification.plot_rank_histogram(real_forecast, ensemble_forecast)

# Main execution
if __name__ == "__main__":
    # Load data
    precip, grid_mapping = load_meteoswiss_data()
    
    # Upscale
    upsampled_precip = upscale_data(precip, grid_mapping)
    
    # Convert to rain rate
    rain_rate = to_rain_rate(upsampled_precip)
    
    # Log-transform
    log_rain_rate = apply_log_transform(rain_rate)
    
    # Handle missing values (already handled in load, but ensure)
    log_rain_rate = np.nan_to_num(log_rain_rate, nan=0)
    
    # Estimate motion field
    motion_field = estimate_motion_field(log_rain_rate, grid_mapping)
    
    # Run ensemble nowcast
    ensemble_nowcast = run_ensemble_nowcast(log_rain_rate, grid_mapping, motion_field)
    
    # Back-transform to rain rates
    rain_rate_ensemble = back_transform_rain_rate(ensemble_nowcast)
    
    # Plot some realizations
    plot_realizations(rain_rate_ensemble, grid_mapping)
    
    # Verify forecasts (using synthetic real forecast for demonstration)
    real_forecast = rain_rate_ensemble[0]  # Use first member as real forecast for demo
    verify_forecasts(real_forecast, rain_rate_ensemble)