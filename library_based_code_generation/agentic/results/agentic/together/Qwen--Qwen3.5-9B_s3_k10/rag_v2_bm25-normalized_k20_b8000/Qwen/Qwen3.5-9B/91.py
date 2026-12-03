import shiny
from shiny import ui, render, reactive, observe
import psutil
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import io
import base64

# Helper function to hide ticks on a matplotlib axis
def hide_ticks(ax):
    ax.tick_params(axis='both', which='both', length=0)

# Fake psutil for Pyodide
class FakePsutil:
    def cpu_percent(self, interval=1):
        return np.random.uniform(0, 100)
    def cpu_times(self):
        return np.random.uniform(0, 100, 8)
    def cpu_count(self):
        return 4
    def getloadavg(self):
        return (0.5, 0.5, 0.5)

# Determine environment and psutil instance
try:
    import pyodide
    IS_PYODIDE = True
    psutil = FakePsutil()
except ImportError:
    IS_PYODIDE = False
    psutil = __import__('psutil')

# Application Layout
app_ui = ui.page_fluid(
    ui.sidebar(
        ui.input_select("colormap", "Select Colormap", choices=["viridis", "plasma", "inferno", "cool", "rainbow"]),
        ui.input_numeric("samples", "Number of Samples", min=10, max=1000, value=100),
        ui.input_numeric("rows", "Table Rows", min=1, max=100, value=20),
        ui.input_action_button("clear_btn", "Clear History"),
        ui.input_action_button("freeze_btn", "Freeze Output")
    ),
    ui.tags.h2("CPU Usage Monitor"),
    ui.output_plot("cpu_plot"),
    ui.output_data_frame("cpu_table")
)

app_server = shiny.server.flux(
    def(input, output, session):
        # State variables
        history = reactive.Value()
        is_frozen = reactive.Value(False)
        
        # Initialize history
        history.set([])
        
        # Function to get CPU usage
        def get_cpu():
            if IS_PYODIDE:
                return psutil.cpu_percent(interval=0.1)
            else:
                return psutil.cpu_percent(interval=0.1)
        
        # Function to add data to history
        def add_data():
            current = get_cpu()
            history.set(history() + [current])
        
        # Function to clear history
        def clear_history():
            history.set([])
        
        # Function to freeze output
        def freeze_output():
            is_frozen.set(True)
            # Add a few dummy points to make it look frozen
            for _ in range(5):
                add_data()
        
        # Function to unfreeze
        def unfreeze_output():
            is_frozen.set(False)
        
        # Reactive observer to collect data
        @reactive.Effect
        @reactive.Cleanup
        def collect_data():
            if not is_frozen():
                add_data()
        
        # Render Plot
        @render.plot
        def cpu_plot():
            data = history()
            if len(data) == 0:
                return None
            
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(data, color='blue')
            ax.set_title(f"CPU Usage ({len(data)} samples)")
            ax.set_xlabel("Sample Index")
            ax.set_ylabel("CPU %")
            
            # Apply selected colormap to the line
            cmap = plt.get_cmap(input.colormap())
            ax.plot(data, color=cmap(0.5), linewidth=2)
            
            # Hide ticks
            hide_ticks(ax)
            
            plt.tight_layout()
            return fig
        
        # Render Table
        @render.data_frame
        def cpu_table():
            data = history()
            if len(data) == 0:
                return None
            
            # Create DataFrame
            df = pd.DataFrame({"CPU %": data})
            
            # Limit rows
            df = df.head(input.rows())
            
            # Convert to Shiny compatible format
            return ui.tags.table(
                ui.tags.tr(
                    ui.tags.th("Sample"),
                    ui.tags.th("CPU %")
                ),
                *[
                    ui.tags.tr(
                        ui.tags.td(i),
                        ui.tags.td(f"{val:.2f}")
                    )
                    for i, val in enumerate(df["CPU %"].values)
                ]
            )

)

if __name__ == "__main__":
    if IS_PYODIDE:
        # For Pyodide, we would typically serve this via a web server or load in a browser
        # This is a placeholder for the Pyodide execution path
        print("Running in Pyodide mode. Load this script in a browser with Pyodide.")
    else:
        shiny.run(app_ui, app_server)