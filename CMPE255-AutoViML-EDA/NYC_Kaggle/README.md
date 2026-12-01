# NYC Airbnb Analysis and Nightly Price Prediction

How accurately can a listing’s location, room type, and review activity predict its nightly price? On 9,777 held-out NYC Airbnb listings, AutoViML CatBoost predicted the advertised price within $54.32 per night on average. That was a 33.3% reduction in mean absolute error compared with using the median training price for every listing.

## Project files

### File & Contents

[01_NYC_Airbnb.ipynb](./01_NYC_Airbnb.ipynb) | Executed Colab notebook with the analysis, model comparisons, and plots

[AB_NYC_2019.csv](./AB_NYC_2019.csv) | Original 2019 NYC Airbnb listings with nightly prices, locations, room types, availability, and review activity

[airbnb_artifacts.zip](./airbnb_artifacts.zip) | Cleaned data, split assignments, cluster profiles, anomaly audit, model scores, test predictions, and diagnostic plot

## Data preparation and exploration

The dataset contained 48,895 listings. I removed 11 with a nightly price of $0, leaving 48,884 paid listings. All 10,052 missing monthly review rates belonged to listings with zero reviews, so I filled those rates with zero. I then split the data into training, validation, and test sets, keeping the room-type proportions consistent across all three.

Room type and location showed clear differences in price. Entire homes and apartments had a median nightly price of $160, compared with $70 for private rooms and $45 for shared rooms. Across boroughs, the median was $150 in Manhattan, $90 in Brooklyn, and $65 in the Bronx.

K-means grouped the training listings into four clusters using details such as location, minimum stay, availability, and review activity. Isolation Forest flagged 294 unusual listings, many belonging to hosts with large portfolios. Removing them changed Ridge’s validation error by only about one cent per night. I used the remaining 29,036 training listings for the AutoViML comparison.

## Price prediction results

I compared Ridge regression, AutoViML Random Forest, and AutoViML CatBoost. CatBoost had the lowest validation mean absolute error (MAE) at $52.89 per night, so I selected it for the final test. Both MAE and root mean squared error (RMSE) are in dollars per night. Lower values are better.

| Model | Test MAE | Test RMSE |
| --- | ---: | ---: |
| Training-median baseline | $81.41 | $181.36 |
| **AutoViML CatBoost** | **$54.32** | **$152.39** |

CatBoost underestimated some of the most expensive listings. Those large misses help explain why its RMSE was much higher than its MAE. The test results measure performance on other NYC listings from the same 2019 dataset.

## Run the notebook

1. Open `01_NYC_Airbnb.ipynb` in Google Colab using a Python 3.12 runtime.
2. Run the package installation cell for NumPy and AutoViML first. Restart the session if prompted.
3. Return to the top, run the cells in order, and upload `AB_NYC_2019.csv` when prompted. Skip the installation cell when you reach it again.
4. Continue through model comparison and test evaluation. The final export cell downloads `airbnb_artifacts.zip`.
