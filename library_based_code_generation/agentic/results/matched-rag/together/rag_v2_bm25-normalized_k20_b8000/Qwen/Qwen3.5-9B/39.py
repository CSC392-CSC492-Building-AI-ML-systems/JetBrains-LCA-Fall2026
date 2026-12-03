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

# Define pressure range for the simulation
pressure = np.linspace(0, 130, 100)  # 0 to 130 GPa

# Create a simple reference model
ref_model = create_reference_model(pressure)

# Example 1: Two minerals mixed in simple mole fractions
# Define two simple minerals (e.g., Olivine and Pyroxene approximations)
# Using MgSiO3 (Perovskite) and MgO (Periclase) as examples
mineral1 = Mineral('MgSiO3', 'perovskite')
mineral2 = Mineral('MgO', 'periclase')

# Set state parameters for both
state1 = State()
state1.set_composition_and_state_from_parameters({'MgSiO3': 1.0}, {'P': 0, 'T': 1000})
state2 = State()
state2.set_composition_and_state_from_parameters({'MgO': 1.0}, {'P': 0, 'T': 1000})

# Create mixture with mole fractions
mixture1 = Mixture()
mixture1.add_mineral(mineral1, 0.5)
mixture1.add_mineral(mineral2, 0.5)

# Compute properties for mixture 1
computed_props1 = mixture1.compute_properties(pressure, temperature=ref_model['temperature'])

# Example 2: Mix of three minerals
mineral3 = Mineral('SiO2', 'stishovite')
state3 = State()
state3.set_composition_and_state_from_parameters({'SiO2': 1.0}, {'P': 0, 'T': 1000})

mixture2 = Mixture()
mixture2.add_mineral(mineral1, 0.3)
mixture2.add_mineral(mineral2, 0.4)
mixture2.add_mineral(mineral3, 0.3)

computed_props2 = mixture2.compute_properties(pressure, temperature=ref_model['temperature'])

# Example 3: Using preset solutions (simulated by predefined ratios)
# In BurnMan, this could be done by loading a predefined mixture from a file
# Here we simulate it by creating a mixture with fixed ratios
mixture3 = Mixture()
mixture3.add_mineral(mineral1, 0.25)
mixture3.add_mineral(mineral2, 0.25)
mixture3.add_mineral(mineral3, 0.5)

computed_props3 = mixture3.compute_properties(pressure, temperature=ref_model['temperature'])

# Example 4: Defining a custom solution (user-defined composition)
# Custom composition: 40% MgSiO3, 30% MgO, 30% SiO2
mixture4 = Mixture()
mixture4.add_mineral(mineral1, 0.4)
mixture4.add_mineral(mineral2, 0.3)
mixture4.add_mineral(mineral3, 0.3)

computed_props4 = mixture4.compute_properties(pressure, temperature=ref_model['temperature'])

# Combine all computed properties
all_computed_Vs = np.vstack([computed_props1['Vs'], computed_props2['Vs'], computed_props3['Vs'], computed_props4['Vs']])
all_computed_Vphi = np.vstack([computed_props1['Vphi'], computed_props2['Vphi'], computed_props3['Vphi'], computed_props4['Vphi']])
all_computed_density = np.vstack([computed_props1['density'], computed_props2['density'], computed_props3['density'], computed_props4['density']])
all_computed_temperature = np.vstack([computed_props1['temperature'], computed_props2['temperature'], computed_props3['temperature'], computed_props4['temperature']])

# Flatten for plotting
all_computed_Vs = all_computed_Vs.flatten()
all_computed_Vphi = all_computed_Vphi.flatten()
all_computed_density = all_computed_density.flatten()
all_computed_temperature = all_computed_temperature.flatten()

# Calculate misfit between computed and reference values
misfit_Vs = np.mean(np.abs(all_computed_Vs - ref_model['Vs']))
misfit_Vphi = np.mean(np.abs(all_computed_Vphi - ref_model['Vphi']))
misfit_density = np.mean(np.abs(all_computed_density - ref_model['density']))
misfit_temperature = np.mean(np.abs(all_computed_temperature - ref_model['temperature']))

print(f"Misfit Vs: {misfit_Vs:.4f} km/s")
print(f"Misfit Vphi: {misfit_Vphi:.4f} km/s")
print(f"Misfit Density: {misfit_density:.4f} kg/m^3")
print(f"Misfit Temperature: {misfit_temperature:.4f} K")

# Plotting
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Plot Vs
axs[0, 0].plot(pressure, ref_model['Vs'], 'r-', label='Reference Vs')
axs[0, 0].plot(pressure, all_computed_Vs, 'b--', label='Computed Vs')
axs[0, 0].set_xlabel('Pressure (GPa)')
axs[0, 0].set_ylabel('Vs (km/s)')
axs[0, 0].set_title('Vs vs Pressure')
axs[0, 0].legend()
axs[0, 0].grid(True)

# Plot Vphi
axs[0, 1].plot(pressure, ref_model['Vphi'], 'r-', label='Reference Vphi')
axs[0, 1].plot(pressure, all_computed_Vphi, 'b--', label='Computed Vphi')
axs[0, 1].set_xlabel('Pressure (GPa)')
axs[0, 1].set_ylabel('Vphi (km/s)')
axs[0, 1].set_title('Vphi vs Pressure')
axs[0, 1].legend()
axs[0, 1].grid(True)

# Plot Density
axs[1, 0].plot(pressure, ref_model['density'], 'r-', label='Reference Density')
axs[1, 0].plot(pressure, all_computed_density, 'b--', label='Computed Density')
axs[1, 0].set_xlabel('Pressure (GPa)')
axs[1, 0].set_ylabel('Density (kg/m^3)')
axs[1, 0].set_title('Density vs Pressure')
axs[1, 0].legend()
axs[1, 0].grid(True)

# Plot Geotherm (Temperature)
axs[1, 1].plot(pressure, ref_model['temperature'], 'r-', label='Reference Temperature')
axs[1, 1].plot(pressure, all_computed_temperature, 'b--', label='Computed Temperature')
axs[1, 1].set_xlabel('Pressure (GPa)')
axs[1, 1].set_ylabel('Temperature (K)')
axs[1, 1].set_title('Temperature vs Pressure')
axs[1, 1].legend()
axs[1, 1].grid(True)

plt.tight_layout()
plt.savefig('seismic_comparison.png', dpi=300)
print("Plot saved as 'seismic_comparison.png'")