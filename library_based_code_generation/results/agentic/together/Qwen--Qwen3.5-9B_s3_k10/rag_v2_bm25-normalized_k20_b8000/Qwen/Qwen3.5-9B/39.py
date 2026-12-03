import numpy as np
import matplotlib.pyplot as plt
from burnman import Mineral, Mixture, SeismicTable, EquationOfState, State

# Define a simple reference model (linear increase in velocity with pressure)
# This simulates a simplified Earth model for comparison
def create_reference_model(pressure_range):
    return {
        'Vs': 6.0 + 0.005 * pressure_range,
        'Vphi': 3.5 + 0.003 * pressure_range,
        'density': 3000 + 0.02 * pressure_range,
        'temperature': 1000 + 0.01 * pressure_range
    }

# Define a simple equation of state for testing (Murnaghan)
eos = EquationOfState('Murnaghan')

# Define base minerals (simplified for demonstration)
# In a real scenario, you would use real mineral names like 'olivine', 'pyrope', etc.
# Here we create synthetic minerals to demonstrate the API usage
mineral1 = Mineral('olivine', eos)
mineral2 = Mineral('pyrope', eos)
mineral3 = Mineral('garnet', eos)

# Define a pressure range for the simulation
pressure = np.linspace(0, 130, 100)  # 0 to 130 GPa

# Initialize a state object
state = State()

# Example 1: Two minerals mixed in simple mole fractions
mixture1 = Mixture([mineral1, mineral2])
mixture1.set_compositions_and_state_from_parameters(
    mole_fractions=[0.5, 0.5],
    pressure=pressure,
    temperature=1000 + 0.01 * pressure
)

# Example 2: Three minerals mixed in simple mole fractions
mixture2 = Mixture([mineral1, mineral2, mineral3])
mixture2.set_compositions_and_state_from_parameters(
    mole_fractions=[0.3, 0.3, 0.4],
    pressure=pressure,
    temperature=1000 + 0.01 * pressure
)

# Example 3: Using preset solutions (simulated by setting specific compositions)
# We'll reuse mixture1 but with different fractions to simulate a "preset"
mixture3 = Mixture([mineral1, mineral2])
mixture3.set_compositions_and_state_from_parameters(
    mole_fractions=[0.7, 0.3],
    pressure=pressure,
    temperature=1000 + 0.01 * pressure
)

# Example 4: Defining a custom solution with a custom EOS or parameters
# For demonstration, we'll create a custom mixture with a specific temperature profile
mixture4 = Mixture([mineral1, mineral2, mineral3])
mixture4.set_compositions_and_state_from_parameters(
    mole_fractions=[0.2, 0.5, 0.3],
    pressure=pressure,
    temperature=1500 + 0.02 * pressure  # Custom geotherm
)

# Compute seismic velocities and properties for all mixtures
# We'll combine all mixtures into a list for batch processing
mixtures = [mixture1, mixture2, mixture3, mixture4]
minerals_list = [mineral1, mineral2, mineral3]

# Compute properties for each mixture
computed_data = []
for mix in mixtures:
    # Get seismic velocities
    Vs = mix.Vs(pressure)
    Vphi = mix.Vphi(pressure)
    density = mix.density(pressure)
    temperature = mix.temperature(pressure)
    
    computed_data.append({
        'Vs': Vs,
        'Vphi': Vphi,
        'density': density,
        'temperature': temperature,
        'mole_fractions': mix.mole_fractions
    })

# Create a reference model for comparison
reference = create_reference_model(pressure)

# Calculate misfit
misfit_Vs = np.mean(np.abs(computed_data[0]['Vs'] - reference['Vs']))
misfit_Vphi = np.mean(np.abs(computed_data[0]['Vphi'] - reference['Vphi']))
misfit_density = np.mean(np.abs(computed_data[0]['density'] - reference['density']))
misfit_temp = np.mean(np.abs(computed_data[0]['temperature'] - reference['temperature']))

print(f"Misfit Vs: {misfit_Vs:.4f} km/s")
print(f"Misfit Vphi: {misfit_Vphi:.4f} km/s")
print(f"Misfit Density: {misfit_density:.4f} kg/m^3")
print(f"Misfit Temperature: {misfit_temp:.4f} K")

# Plotting
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Plot Vs
axs[0, 0].plot(pressure, reference['Vs'], 'r-', label='Reference', linewidth=2)
axs[0, 0].plot(pressure, computed_data[0]['Vs'], 'b--', label='Computed (Mixture 1)', linewidth=2)
axs[0, 0].set_xlabel('Pressure (GPa)')
axs[0, 0].set_ylabel('Vs (km/s)')
axs[0, 0].set_title('Shear Wave Velocity (Vs)')
axs[0, 0].legend()
axs[0, 0].grid(True)

# Plot Vphi
axs[0, 1].plot(pressure, reference['Vphi'], 'r-', label='Reference', linewidth=2)
axs[0, 1].plot(pressure, computed_data[0]['Vphi'], 'b--', label='Computed (Mixture 1)', linewidth=2)
axs[0, 1].set_xlabel('Pressure (GPa)')
axs[0, 1].set_ylabel('Vphi (km/s)')
axs[0, 1].set_title('P-wave Velocity (Vphi)')
axs[0, 1].legend()
axs[0, 1].grid(True)

# Plot Density
axs[1, 0].plot(pressure, reference['density'], 'r-', label='Reference', linewidth=2)
axs[1, 0].plot(pressure, computed_data[0]['density'], 'b--', label='Computed (Mixture 1)', linewidth=2)
axs[1, 0].set_xlabel('Pressure (GPa)')
axs[1, 0].set_ylabel('Density (kg/m^3)')
axs[1, 0].set_title('Density')
axs[1, 0].legend()
axs[1, 0].grid(True)

# Plot Geotherm (Temperature)
axs[1, 1].plot(pressure, reference['temperature'], 'r-', label='Reference', linewidth=2)
axs[1, 1].plot(pressure, computed_data[0]['temperature'], 'b--', label='Computed (Mixture 1)', linewidth=2)
axs[1, 1].set_xlabel('Pressure (GPa)')
axs[1, 1].set_ylabel('Temperature (K)')
axs[1, 1].set_title('Geotherm (Temperature)')
axs[1, 1].legend()
axs[1, 1].grid(True)

plt.tight_layout()
plt.savefig('burnman_mineral_comparison.png', dpi=300)
print("Plot saved as 'burnman_mineral_comparison.png'")