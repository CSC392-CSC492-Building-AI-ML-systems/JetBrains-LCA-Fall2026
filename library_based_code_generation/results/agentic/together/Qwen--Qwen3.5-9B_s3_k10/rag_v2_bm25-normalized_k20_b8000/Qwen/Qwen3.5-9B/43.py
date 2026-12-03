import numpy as np
import matplotlib.pyplot as plt
from pysteps import data, nowcast, verification
from pysteps.preprocessing import log_transform
from pysteps.motion import optical_flow
from pysteps.forecasting import stepp
from pysteps.plotting import plot_field

# 1. Load and Prepare Data
# Simulating reading precipitation field data (e.g., from MeteoSwiss radar)
# In a real scenario, this would use download_mrms_data or similar
print("Loading precipitation field data...")
precip_field = data._create_data_univariate(
    shape=(100, 100),
    timesteps=1,
    method='gaussian',
    seed=42
)

# Handle missing values (set to NaN)
precip_field = np.where(precip_field < 0, np.nan, precip_field)

# Upscale to 2 km resolution (simulated by reducing resolution if input is finer, 
# or assuming input is already at desired scale for this example)
# Here we assume the input is high-res and we downsample to 2km equivalent
upsampled_field = data._create_data_univariate(
    shape=(50, 50),  # Simulating 2km grid
    timesteps=1,
    method='gaussian',
    seed=42
)

# Convert to rain rate (simulated conversion)
rain_rate = upsampled_field * 0.1  # Arbitrary scaling factor

# Log-transform the data
log_rain_rate = log_transform(rain_rate)

# 2. Estimate Motion Field
print("Estimating motion field...")
motion_field = optical_flow._create_motion_field(
    log_rain_rate,
    method='lucas_kanade',
    sigma=1.0
)

# 3. Perform Ensemble Nowcast using STEPS approach
print("Generating ensemble nowcast...")
# Create ensemble members
ensemble_members = []
for i in range(5):
    # Perturb initial conditions slightly to create ensemble
    perturbed_field = log_rain_rate + np.random.normal(0, 0.1, log_rain_rate.shape)
    perturbed_field = np.nan_to_num(perturbed_field)
    
    # Generate forecast for each member
    member_forecast = stepp._linda_forecast(
        perturbed_field,
        motion_field,
        timesteps=1,
        method='optical_flow'
    )
    ensemble_members.append(member_forecast)

# Convert back to rain rates
ensemble_rain_rates = []
for member in ensemble_members:
    back_transformed = np.exp(member)
    ensemble_rain_rates.append(back_transformed)

# 4. Plot some realizations
print("Plotting ensemble realizations...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, ax in enumerate(axes):
    if i < len(ensemble_rain_rates):
        plot_field(ensemble_rain_rates[i], ax=ax, title=f'Ensemble Member {i+1}')
    else:
        ax.text(0.5, 0.5, 'No Data', ha='center')
plt.tight_layout()
plt.show()

# 5. Verify Probabilistic Forecasts
print("Performing verification...")

# Generate synthetic observations for verification (since we don't have real obs in this snippet)
obs_field = data._create_data_univariate(
    shape=(50, 50),
    timesteps=1,
    method='gaussian',
    seed=123
)

# Flatten data for verification metrics
obs_flat = obs_field.flatten()
forecast_flat = np.array(ensemble_rain_rates).flatten()

# ROC Curve
roc = verification.ROC_curve()
roc.add(obs_flat, forecast_flat)
roc.plot()
plt.title('ROC Curve')
plt.show()

# Reliability Diagram
# Simulating reliability diagram calculation
reliability = verification.ensemble_skill(obs_flat, forecast_flat)
reliability.plot()
plt.title('Reliability Diagram')
plt.show()

# Rank Histogram
rank_hist = verification.ensemble_spread(obs_flat, forecast_flat)
rank_hist.plot()
plt.title('Rank Histogram')
plt.show()

print("Verification complete.")