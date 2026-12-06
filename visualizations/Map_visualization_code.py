
import pandas as pd
import plotly.express as px

# Load dataset
df = pd.read_csv("preds.csv")

# Create animated US map using predicted values
fig = px.choropleth(
    df,
    locations="state",
    locationmode="USA-states",
    color="predictions",
    animation_frame="year",
    scope="usa",
    color_continuous_scale="Blues",
    range_color=(
        df["predictions"].min(),
        df["predictions"].max()
    ),
    hover_data=[
        "predictions",
        "minimum_wage",
        "hpi",
        "home_price",
        "unemployment_rate",
        "region_division"
    ],
    title="Predicted Gross Housing Vacancy Rates by State"
)

fig.update_layout(
    coloraxis_colorbar_title="Predicted Vacancy Rate (%)"
)

fig.show()

# Save interactive map
fig.write_html("predicted_vacancy_map.html")
