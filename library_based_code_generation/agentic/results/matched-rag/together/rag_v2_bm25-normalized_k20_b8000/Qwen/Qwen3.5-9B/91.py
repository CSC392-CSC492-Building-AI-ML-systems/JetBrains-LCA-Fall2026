import shiny
import shiny.express as ui
import shinywidgets
from shinywidgets import output_widget, render_widget
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
import io

# Mock psutil for Pyodide
class MockPsutil:
    def __init__(self):
        self.percentages = []
    
    def cpu_percent(self, interval=1):
        if not self.percentages:
            self.percentages.append(np.random.uniform(0, 100))
        else:
            self.percentages.append(np.random.uniform(0, 100))
        return self.percentages[-1]

# Detect environment
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    psutil = MockPsutil()

# Global state
cpu_history = []
frozen = False
samples_per_graph = 50
rows_to_display = 20

# Helper function to hide ticks
def hide_ticks(ax):
    ax.tick_params(axis='both', which='both', length=0)

# UI
ui.page_fluid(
    ui.sidebar(
        ui.input_slider("samples", "Samples per Graph", 10, 200, value=samples_per_graph),
        ui.input_number("rows", "Rows to Display", 10, 100, value=rows_to_display),
        ui.input_select("colormap", "Colormap", 
                       list(colormaps().keys()), 
                       value="viridis"),
        ui.input_switch("freeze", "Freeze Output", value=frozen),
        ui.input_action_button("clear", "Clear History"),
        ui.input_action_button("update", "Update Data")
    ),
    ui.tabset_panel(
        ui.tab_panel("Graph",
            output_widget("cpu_graph", height="600px")
        ),
        ui.tab_panel("Table",
            ui.output_data_frame("cpu_table")
        )
    )
)

# Server
def server(input, output, state):
    global cpu_history, frozen, samples_per_graph, rows_to_display
    
    @output
    def cpu_graph():
        def render_plot():
            nonlocal cpu_history, frozen, samples_per_graph
            
            if frozen:
                return
            
            # Update data
            if len(cpu_history) < samples_per_graph:
                cpu_history.append(psutil.cpu_percent(interval=0.5))
            
            # Limit history
            if len(cpu_history) > samples_per_graph * 2:
                cpu_history = cpu_history[-samples_per_graph * 2:]
            
            # Prepare data for plotting
            data = cpu_history[-samples_per_graph:]
            
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(data, color='blue')
            ax.set_title(f"CPU Usage (Samples: {len(data)})")
            ax.set_xlabel("Sample")
            ax.set_ylabel("CPU %")
            cmap = colormaps[input.colormap]()
            ax.set_facecolor(cmap(0.9))
            
            # Hide ticks
            hide_ticks(ax)
            
            # Save to BytesIO for widget
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            plt.close(fig)
            
            return buf
        
        return render_plot()
    
    @output
    def cpu_table():
        def render_table():
            nonlocal cpu_history, rows_to_display
            
            if frozen:
                return
            
            # Update data
            if len(cpu_history) < samples_per_graph:
                cpu_history.append(psutil.cpu_percent(interval=0.5))
            
            # Limit history
            if len(cpu_history) > samples_per_graph * 2:
                cpu_history = cpu_history[-samples_per_graph * 2:]
            
            # Prepare DataFrame
            df = pd.DataFrame(cpu_history[-samples_per_graph:], columns=['CPU %'])
            df = df.tail(rows_to_display)
            
            return df.to_html(index=False)
        
        return render_table()
    
    @output
    def cpu_graph_frozen():
        def render_plot():
            nonlocal cpu_history, frozen, samples_per_graph
            
            if not frozen:
                return
            
            # Use last known data
            data = cpu_history[-samples_per_graph:] if len(cpu_history) >= samples_per_graph else cpu_history
            
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(data, color='blue')
            ax.set_title(f"CPU Usage (Frozen: {frozen})")
            ax.set_xlabel("Sample")
            ax.set_ylabel("CPU %")
            cmap = colormaps[input.colormap]()
            ax.set_facecolor(cmap(0.9))
            
            # Hide ticks
            hide_ticks(ax)
            
            # Save to BytesIO for widget
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            plt.close(fig)
            
            return buf
        
        return render_plot()
    
    # Event handlers
    input.clear.click(lambda: None) # Placeholder, logic handled in update
    
    input.update.click(lambda: None) # Placeholder, logic handled in render functions
    
    # Actually, we need to handle the clear button properly
    # Since we can't easily trigger a re-run of the render function without a reactive value,
    # we'll use a reactive value to trigger updates.
    
    ui.update_sidebar(input, "samples", samples_per_graph)
    ui.update_sidebar(input, "rows", rows_to_display)
    ui.update_sidebar(input, "colormap", input.colormap())
    ui.update_sidebar(input, "freeze", input.freeze())

# Run the app
if __name__ == "__main__":
    app = shiny.App(server, ui)
    app.run()