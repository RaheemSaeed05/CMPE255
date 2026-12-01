# CMPE 255 – Exploratory Data Analysis and Prediction with AutoViML

I used two datasets to answer different prediction questions. For the NYC Airbnb project, I used listing details to estimate the advertised nightly price. For the Air Quality project, I used hourly sensor readings to forecast the next hour’s carbon monoxide (CO) concentration. Both projects cover data cleaning, exploratory analysis, clustering, anomaly detection, feature selection, and model evaluation.

## YouTube walkthroughs

- **Part 1 – NYC Airbnb:** YouTube: https://youtu.be/Mp7fKWdEAgg
- **Part 2 – Air Quality:** YouTube: https://youtu.be/5oyvGl7JSSc

## Part 1 – NYC Airbnb Nightly Price Prediction

Room type and location showed clear differences in price. In the 2019 NYC dataset, entire homes and apartments had a median nightly price of $160, compared with $70 for private rooms. I tested whether those details, along with availability and review activity, could improve on predicting the same median price for every listing.

On 9,777 held-out listings, AutoViML CatBoost reduced mean absolute error from **$81.41 to $54.32 per night**, a **33.3% improvement** over the training-median baseline. Some of the largest errors came from underestimating expensive listings.

[Project README](./NYC_Kaggle/README.md) · [Executed notebook](./NYC_Kaggle/01_NYC_Airbnb.ipynb) · [Dataset](./NYC_Kaggle/AB_NYC_2019.csv) · [Results and artifacts](./NYC_Kaggle/airbnb_artifacts.zip)

## Part 2 – Air Quality and Next-Hour CO Forecasting

CO readings tended to peak around 9 AM and 7 PM. I combined time of day, recent CO readings, and other sensor measurements to predict the next hour’s concentration. I kept the data in chronological order so the final test measured how the model performed on a later period.

Across 1,781 hourly forecasts, AutoViML CatBoost reduced mean absolute error from **0.521 to 0.441 mg/m³**, about a **15% improvement** over carrying the current CO reading forward. The model followed the daily pattern but underestimated several sharp peaks.

[Project README](./Air_quality/README.md) · [Executed notebook](./Air_quality/02_Air_Quality_TimeSeries.ipynb) · [Dataset](./Air_quality/AirQuality.csv) · [Results and artifacts](./Air_quality/air_quality_artifacts.zip)
