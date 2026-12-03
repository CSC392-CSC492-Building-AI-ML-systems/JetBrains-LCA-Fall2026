from bokeh.application import Application
from bokeh.models import ColumnDataSource, Select
from bokeh.plotting import figure, output_file, show
from bokeh.layouts import column
from bokeh.server.server import Server
from bokeh.io import curdoc
import pandas as pd
import numpy as np
import threading
import time

# Mock data generation since load_population is not a standard Bokeh API
def generate_population_data():
    years = list(range(2000, 2030))
    locations = ['City A', 'City B', 'City C']
    data = []
    for loc in locations:
        for year in years:
            base_pop = np.random.randint(10000, 50000)
            male_known = base_pop * np.random.uniform(0.48, 0.52)
            female_known = base_pop - male_known
            male_pred = male_known * np.random.uniform(1.05, 1.15)
            female_pred = female_known * np.random.uniform(1.05, 1.15)
            data.append({
                'Location': loc,
                'Year': year,
                'Male_Known': male_known,
                'Female_Known': female_known,
                'Male_Predicted': male_pred,
                'Female_Predicted': female_pred
            })
    return pd.DataFrame(data)

df = generate_population_data()

def get_population_pyramid_data(source, location, year):
    mask = (source['Location'] == location) & (source['Year'] == year)
    data = source.loc[mask]
    if len(data) == 0:
        return None
    male_known = data['Male_Known'].values[0]
    female_known = data['Female_Known'].values[0]
    male_pred = data['Male_Predicted'].values[0]
    female_pred = data['Female_Predicted'].values[0]
    return {
        'x': [male_known, female_known, male_pred, female_pred],
        'y': [0, 0, 0, 0],
        'age': ['Male Known', 'Female Known', 'Male Pred', 'Female Pred'],
        'gender': ['Male', 'Female', 'Male', 'Female'],
        'type': ['bar', 'bar', 'bar', 'bar']
    }

def get_line_chart_data(source, location, year):
    mask = (source['Location'] == location) & (source['Year'] == year)
    data = source.loc[mask]
    if len(data) == 0:
        return None
    return {
        'x': data['Year'].values,
        'known': data['Male_Known'].values + data['Female_Known'].values,
        'predicted': data['Male_Predicted'].values + data['Female_Predicted'].values
    }

def init_app():
    source = ColumnDataSource(df)
    
    location_select = Select(options=df['Location'].unique().tolist(), value=df['Location'].iloc[0], title="Location")
    year_select = Select(options=df['Year'].unique().tolist(), value=df['Year'].iloc[0], title="Year")
    
    def update_plots(attr, old, new):
        loc = location_select.value
        yr = year_select.value
        
        pyramid_data = get_population_pyramid_data(source, loc, yr)
        line_data = get_line_chart_data(source, loc, yr)
        
        if pyramid_data:
            pyramid_source = ColumnDataSource(pyramid_data)
            p1 = figure(title=f"Population Pyramid: {loc} ({yr})", x_axis_type="linear", y_axis_type="linear", width=600, height=400)
            p1.vbar(x='x', top='y', width=0.8, source=pyramid_source, legend_field='gender', line_color='black')
            p1.legend.location = "top_center"
            p1.xaxis.axis_label = "Population"
            p1.yaxis.axis_label = "Age Group"
            p1.yaxis.visible = False
            p1.xaxis.visible = False
            p1.grid.visible = False
            
            # Custom y-axis for pyramid
            p2 = figure(title=f"Population Pyramid: {loc} ({yr})", x_axis_type="linear", y_axis_type="linear", width=600, height=400)
            p2.vbar(x='x', top='y', width=0.8, source=pyramid_source, legend_field='gender', line_color='black')
            p2.legend.location = "top_center"
            p2.xaxis.axis_label = "Population"
            p2.yaxis.axis_label = "Age Group"
            p2.yaxis.visible = False
            p2.xaxis.visible = False
            p2.grid.visible = False
            
            # Combine plots for pyramid effect
            combined = column(p1, p2, width=600)
        else:
            combined = None
            
        if line_data:
            p3 = figure(title=f"Population Trend: {loc} ({yr})", x_axis_type="linear", y_axis_type="linear", width=600, height=400)
            p3.line(x='x', y='known', source=line_data, color='blue', legend_label='Known')
            p3.line(x='x', y='predicted', source=line_data, color='red', legend_label='Predicted')
            p3.legend.location = "top_left"
            p3.xaxis.axis_label = "Year"
            p3.yaxis.axis_label = "Population"
            p3.grid.grid_line_color = None
        else:
            p3 = None
            
        if combined and p3:
            layout = column(combined, p3)
        elif combined:
            layout = combined
        elif p3:
            layout = p3
        else:
            layout = None
            
        curdoc().root.refbox.children = [layout] if layout else []

    location_select.on_change('value', update_plots)
    year_select.on_change('value', update_plots)
    
    doc = curdoc()
    doc.add_root(column(location_select, year_select))
    update_plots(None, None, None)

if __name__ == "__main__":
    output_file("widget.html")
    app = Application(init_app)
    server = Server({'/': app}, port=5007)
    server.start()
    print("Bokeh server running at http://localhost:5007")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()
        print("Server stopped.")