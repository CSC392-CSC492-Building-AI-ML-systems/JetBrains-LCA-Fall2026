from bokeh.application import Application
from bokeh.models import ColumnDataSource, Select
from bokeh.plotting import figure, output_file, show
from bokeh.layouts import column, row
from bokeh.io import curdoc
import pandas as pd
import numpy as np

# Mock data generation since load_population is not a standard Bokeh API
def generate_population_data():
    years = list(range(2000, 2030))
    locations = ['City A', 'City B', 'City C']
    data = []
    for loc in locations:
        for year in years:
            base_pop = np.random.randint(100000, 500000)
            male_known = int(base_pop * np.random.uniform(0.48, 0.52))
            female_known = base_pop - male_known
            male_pred = int(male_known * np.random.uniform(1.05, 1.15))
            female_pred = int(female_known * np.random.uniform(1.05, 1.15))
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

def callback(doc):
    source = ColumnDataSource(df)
    
    # Dropdowns
    location_select = Select(title="Location", value="City A", options=df['Location'].unique().tolist())
    year_select = Select(title="Year", value=2020, options=df['Year'].unique().tolist())
    
    # Population Pyramid
    p1 = figure(title="Population Pyramid", x_axis_type="linear", y_axis_type="linear",
                width=600, height=400, toolbar_location=None)
    p1.xaxis.major_label_orientation = 0.7
    
    # Filter data
    filtered_df = df[(df['Location'] == location_select.value) & (df['Year'] == year_select.value)]
    
    # Male bars (left side)
    p1.vbar(x=filtered_df['Male_Known'], top=filtered_df['Male_Known'], bottom=0, width=0.9,
            source=filtered_df, legend_label="Male Known", color="steelblue")
    p1.vbar(x=-filtered_df['Female_Known'], top=filtered_df['Female_Known'], bottom=0, width=0.9,
            source=filtered_df, legend_label="Female Known", color="coral")
    
    # Predicted bars (overlay or separate, here overlaying with transparency for demo)
    p1.vbar(x=filtered_df['Male_Predicted'], top=filtered_df['Male_Predicted'], bottom=0, width=0.8,
            source=filtered_df, legend_label="Male Predicted", color="lightblue", alpha=0.5)
    p1.vbar(x=-filtered_df['Female_Predicted'], top=filtered_df['Female_Predicted'], bottom=0, width=0.8,
            source=filtered_df, legend_label="Female Predicted", color="lightcoral", alpha=0.5)
    
    p1.legend.location = "top_left"
    p1.legend.click_policy = "hide"
    
    # Line Chart
    p2 = figure(title="Population Trends", x_axis_type="linear", y_axis_type="linear",
                width=600, height=400, toolbar_location=None)
    p2.xaxis.major_label_orientation = 0.7
    
    # Known line
    p2.line(x=filtered_df['Year'], y=filtered_df['Male_Known'], line_width=2,
            source=filtered_df, legend_label="Male Known", color="steelblue")
    p2.line(x=filtered_df['Year'], y=filtered_df['Female_Known'], line_width=2,
            source=filtered_df, legend_label="Female Known", color="coral")
    
    # Predicted line
    p2.line(x=filtered_df['Year'], y=filtered_df['Male_Predicted'], line_width=2,
            source=filtered_df, legend_label="Male Predicted", color="lightblue", alpha=0.5)
    p2.line(x=filtered_df['Year'], y=filtered_df['Female_Predicted'], line_width=2,
            source=filtered_df, legend_label="Female Predicted", color="lightcoral", alpha=0.5)
    
    p2.legend.location = "top_left"
    p2.legend.click_policy = "hide"
    
    # Layout
    layout = column(row(p1, p2), location_select, year_select)
    doc.add_root(layout)

doc = curdoc()
doc.add_root(column(row(doc.select_one('.bk-root').children[0], doc.select_one('.bk-root').children[1]),
                    doc.select_one('.bk-root').children[2], doc.select_one('.bk-root').children[3]))

# Re-implementing callback logic properly for Bokeh Server
def update_plots(doc):
    source = ColumnDataSource(df)
    
    location_select = doc.select_one("select[value='Location']")
    year_select = doc.select_one("select[value='Year']")
    
    if location_select is None or year_select is None:
        return

    filtered_df = df[(df['Location'] == location_select.value) & (df['Year'] == year_select.value)]
    
    # Update Pyramid
    p1 = doc.select_one("figure[title='Population Pyramid']")
    if p1:
        p1.data_source.data = {
            'Male_Known': filtered_df['Male_Known'].values,
            'Female_Known': filtered_df['Female_Known'].values,
            'Male_Predicted': filtered_df['Male_Predicted'].values,
            'Female_Predicted': filtered_df['Female_Predicted'].values
        }
        p1.title.text = f"Population Pyramid - {location_select.value} ({year_select.value})"
    
    # Update Line Chart
    p2 = doc.select_one("figure[title='Population Trends']")
    if p2:
        p2.data_source.data = {
            'Year': filtered_df['Year'].values,
            'Male_Known': filtered_df['Male_Known'].values,
            'Female_Known': filtered_df['Female_Known'].values,
            'Male_Predicted': filtered_df['Male_Predicted'].values,
            'Female_Predicted': filtered_df['Female_Predicted'].values
        }
        p2.title.text = f"Population Trends - {location_select.value} ({year_select.value})"

# Setup Callbacks
location_select = Select(title="Location", value="City A", options=df['Location'].unique().tolist())
year_select = Select(title="Year", value=2020, options=df['Year'].unique().tolist())

p1 = figure(title="Population Pyramid", x_axis_type="linear", y_axis_type="linear", width=600, height=400)
p1.xaxis.major_label_orientation = 0.7
p1.data_source = ColumnDataSource(df)
p1.vbar(x='Male_Known', top='Male_Known', bottom=0, width=0.9, source='data', legend_label="Male Known", color="steelblue")
p1.vbar(x=-'Female_Known', top='Female_Known', bottom=0, width=0.9, source='data', legend_label="Female Known", color="coral")
p1.vbar(x='Male_Predicted', top='Male_Predicted', bottom=0, width=0.8, source='data', legend_label="Male Predicted", color="lightblue", alpha=0.5)
p1.vbar(x=-'Female_Predicted', top='Female_Predicted', bottom=0, width=0.8, source='data', legend_label="Female Predicted", color="lightcoral", alpha=0.5)
p1.legend.location = "top_left"
p1.legend.click_policy = "hide"

p2 = figure(title="Population Trends", x_axis_type="linear", y_axis_type="linear", width=600, height=400)
p2.xaxis.major_label_orientation = 0.7
p2.data_source = ColumnDataSource(df)
p2.line(x='Year', y='Male_Known', line_width=2, source='data', legend_label="Male Known", color="steelblue")
p2.line(x='Year', y='Female_Known', line_width=2, source='data', legend_label="Female Known", color="coral")
p2.line(x='Year', y='Male_Predicted', line_width=2, source='data', legend_label="Male Predicted", color="lightblue", alpha=0.5)
p2.line(x='Year', y='Female_Predicted', line_width=2, source='data', legend_label="Female Predicted", color="lightcoral", alpha=0.5)
p2.legend.location = "top_left"
p