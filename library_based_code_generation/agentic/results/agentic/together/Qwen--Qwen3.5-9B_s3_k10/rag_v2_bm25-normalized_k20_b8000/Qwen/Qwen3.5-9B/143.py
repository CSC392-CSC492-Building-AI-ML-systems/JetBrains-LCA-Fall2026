from shiny import App, ui, render
from shiny.express import input, render as render_ex

# Define the UI with three columns
page_body = ui.page_fluid(
    ui.layout_columns(
        # First Column: Controls
        ui.column(
            3,
            ui.input_slider("control_a", "Control A", 1, 10, 5),
            ui.input_select("control_b", "Control B", choices=["Option 1", "Option 2", "Option 3"], selected="Option 1")
        ),
        # Second Column: Inputs controlled by first two
        ui.column(
            3,
            ui.output_text("output_second_col"),
            ui.input_text("input_second", "Input Second", value="Default Second")
        ),
        # Third Column: Inputs and Tabset
        ui.column(
            3,
            ui.input_checkbox("input_third", "Checkbox Third", value=False),
            ui.input_numeric("input_fourth", "Numeric Fourth", value=0.0),
            ui.tabset_panel(
                ui.tab_panel("Tab 1", ui.output_text("output_tab1")),
                ui.tab_panel("Tab 2", ui.output_text("output_tab2"))
            )
        )
    )
)

app_ui = ui.page_fluid(page_body)

def server():
    # Update second column based on first two inputs
    with render_ex.text("output_second_col") as r:
        r << f"Control A: {input.control_a()}, Control B: {input.control_b()}"
    
    # Update third column inputs based on first two inputs
    with render_ex.text("output_tab1") as r:
        r << f"Tab 1: Control A={input.control_a()}, Control B={input.control_b()}, Input Third={input.input_third()}"
    
    with render_ex.text("output_tab2") as r:
        r << f"Tab 2: Control A={input.control_a()}, Control B={input.control_b()}, Input Fourth={input.input_fourth()}"

app = App(app_ui, server)