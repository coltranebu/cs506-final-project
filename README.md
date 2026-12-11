# Final Report
**Doyoung Kim, Coltrane Margosian, Zohaib Mohammad, Yewon Yun**

## Building and Running
### Requirements
* Python 3
* GNU Make
* pip
### Installation
Clone the repository and navigate to its root directory:
```
git clone https://github.com/coltranebu/cs506-final-project.git
cd cs506-final-project
```
Install all project dependencies:
```
make install
```
### Running the Project
Run the main program:
```
make run
```
### Running Tests
Run the project's test suite:
```
make test
```
### Cleaning
Remove Python cache files:
```
make clean
```
### Alternative Execution
The project can be executed by running `src/main.py` with `src/utils.py` in the same directory.
The following libraries should be installed:
* numpy
* pandas
* scikit-learn
* statsmodels
* matplotlib
* plotly
* pytest
## Background
The goal of the project was to produce a model which could predict a gross housing vacancy rate given a U.S. state, a year, and their corresponding minimum wage, unemployment rate, and Zillow average home price.

## Data Collection
We chose the following data because we felt that each is a good indicator of the state of the U.S. economy or the housing market. Most clearly, Zillow average home price and house price index are both direct reflections of the affordability of housing. We hypothesize that as the price of housing increases, the housing vacancy rate increases with it. Unemployment rate and minimum wage are indicators of the wider economic state: both of these factors are indicative of the economic stability of the individuals for that state and year, which may tie to the housing market and more specifically housing vacancy rate. Minimum wage may additionally be an indicator of how progressive a state is, as minimum wage is generally higher in more progressive states. This may reveal a potential correlation between the political leaning of its state and its housing vacancy rate.

Our data was collected in CSV format from various online sources. Each of these CSV files contained a U.S. state, a year, and whatever other features being examined (e.g. minimum wage):
* Minimum wage (the maximum of the state minimum wage and the federal minimum wage): Federal Reserve Bank of St. Louis - https://fred.stlouisfed.org/release?rid=387
* Unemployment rate: https://www.bls.gov/lau/rdscnp16.htm 
* Zillow average home price (average price of homes from the 35th to 65th percentiles): https://www.zillow.com/research/data/ 
* House price index: https://www.fhfa.gov/data/hpi 
* Gross housing vacancy rate (statistic combining rental vacancy rate and home vacancy rate): U.S. Census Bureau - https://www.census.gov/housing/hvs/data/prevann.html

## Data Cleaning
The data that we collected spanned a wide range of years. For example, our minimum wage data spanned from 1968 to 2026, while our gross vacancy rate data spanned from 2005 to 2025. We had to limit our years of focus to those with data, so we chose to limit our data to those corresponding from the year 2005 to the year 2025. Some basic data from this timespan was missing. For example, the U.S. Census Bureau's data for the minimum wage rate for Arizona spans from only 2007 to 2026. We looked through all the data and manually filled in the few instances of missing data using other sources. In the case of minimum wages, we retrieved data to fill in our missing data from the Economic Policy Institute. The territories we considered were the 50 U.S. states and Washington, D.C. because those were the territories with the most data available. Finally, all of our data was processed by data_cleaning.ipynb, which reshaped every CSV file using numpy and pandas and exported a standardized CSV for each of our datasets, as well as one file containing all of our data. This file containing all data between 2005 and 2025 was what we used to produce our model.

## Feature Extraction
In addition to the basic features we gathered in our data collection, we extracted some relevant features.

We have one additional categorical feature: 
* U.S. Census Bureau defined region, in order to consider physical geography in our model

We have additional numeric features:
* State minimum wage to federal minimum wage ratio
* Year-level national means for unemployment rate, HPI, and the above ratio, to see if national conditions affect state-level vacancy rates
* Lagged features: features from one and two years prior to account for delayed reactions in the housing market, and the target from one year prior as the previous value is significant when considering data over time.
These features work to provide a more comprehensive consideration of the overall context surrounding each data point and aids in the creation of models based on general trends over time.

## Model Training & Evaluation
We used two models to predict our target: ridge regression and ARIMA. The reason for this was that since our dataset is very small, consisting only of 1071 rows, it is very prone to overfitting. Therefore, we preferred a simpler model like ridge (which also inherently penalizes overfitting) over XGBoost, random forest, etc. In addition, we mixed our ridge model with ARIMA, which is often used to fit time-series data and predict future values. The model was trained on all features between 2007 and 2022, leaving room to test on the features between 2023 and 2025.

In order to evaluate our model, it was tested on the data between 2023 and 2025. From this testing, we would gain a root mean square error (RMSE) value which would tell us how much from the actual target the model's prediction generally deviated. Additionally, our model would be compared to another which only considers the previous year's target in order to confirm that our model is more valuable than just replicating the previous year. Failure cases would include the model having an unreasonably high RMSE and the model not being notably more accurate than just replicating the previous year's housing vacancy rate.

## Results and Visualizations
Our RMSE results from the model being applied to the 2023-2025 data were as follows:
| Ridge regression | 0.8294 |
| ARIMA | 0.8988 |
| Ridge + ARIMA | 0.8350 |
| Persistence | 0.8500 |
Note: "Persistence" refers to simply considering the previous year's housing vacancy rate.

Based on these results, it would seem that ridge regression creates a better model than ARIMA. ARIMA performs worse than persistence, though ridge regression performs slightly better: ridge regression has an RMSE of 0.8294, while persistence has an RMSE of 0.8500. This is a difference of 0.0206, which is overall not very significant, however.

By far the most significant feature, besides each state, is the previous year's housing vacancy rate, which is unsurprising given the fact that the data is over time. This feature's coefficient is 3.3293. The next most significant feature is the national mean minimum wage, which has a coefficient of -0.3921. Beyond these features, the significance of each taper, with the most significant including U.S. Census Bureau region, home price, and unemployment rate.

Visualizations are present in the visualizations folder.
