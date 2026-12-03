from shiny import App, ui, render
from shiny.express import render, input, session

# Define the UI with three columns
page_body = ui.page_fluid(
    ui.row(
        ui.column(
            3,
            ui.input_text("control_input_1", "Control Input 1", "Default 1"),
            ui.input_numeric("control_input_2", "Control Input 2", 10, min=0, max=100)
        ),
        ui.column(
            3,
            ui.output_text("dynamic_text"),
            ui.input_text("dependent_input_1", "Dependent Input 1", ""),
            ui.input_numeric("dependent_input_2", "Dependent Input 2", 0)
        ),
        ui.column(
            6,
            ui.input_text("third_col_input", "Third Column Input", "Initial"),
            ui.input_numeric("third_col_num", "Third Column Number", 5),
            ui.tabset_panel(
                ui.tab_panel("Tab 1", ui.output_text("tab1_text")),
                ui.tab_panel("Tab 2", ui.output_text("tab2_text"))
            )
        )
    )
)

app_ui = ui.page_fluid(page_body)

def server(input, output, session):
    # Logic to update second column based on first two inputs
    @output
    @render.text
    def dynamic_text():
        val1 = input.control_input_1()
        val2 = input.control_input_2()
        return f"Control 1: {val1}, Control 2: {val2}"
    
    # Update dependent inputs based on controls
    @output
    @render.text
    def dependent_text():
        return f"Dependent values updated based on controls."
    
    # Logic to update third column based on first two inputs
    @output
    @render.text
    def tab1_text():
        return f"Tab 1 Content: {input.control_input_1()} + {input.control_input_2()}"
    
    @output
    @render.text
    def tab2_text():
        return f"Tab 2 Content: {input.control_input_1()} * {input.control_input_2()}"

app = App(app_ui, server)