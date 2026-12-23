# Lab 12: Bicycle Demand Planner

## User and decision
A rental station operator decides whether to send extra bicycles for a given hour.
Cutoff: 100 rentals per hour, a scenario assumption about available capacity.
A missed shortage loses customers; an unneeded delivery only costs a trip.

## Data
UCI Bike Sharing Dataset, `hour.csv` (Fanaee-T, H., 2013, CC BY 4.0), downloaded from the GitHub mirror
below. Place it at `data/hour.csv`. Washington, D.C., 2011 to 2012.
Units: rentals per hour, temperature in °C (normalised value x 47 - 8), humidity in % (value x 100).

- Official page: <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>
- File used: <https://raw.githubusercontent.com/muditp19/UCI_Bike-sharing-dataset/master/hour.csv>

Inputs: hour, weekday, month, holiday, weather, temperature, humidity.
Excluded: `instant`, `dteday`, and `casual`/`registered` (they add up to the target).

## Pandas findings
- 17,379 rows before and after cleaning; no missing values or duplicates.
- 22 rows have 0% humidity, which is implausible. They are kept, with humidity treated as missing and
  imputed using the training median.
- Demand changes sharply by hour, so hour is one-hot encoded instead of treated as a straight-line number.

## Split (time order, no shuffling, so no seed is needed for it; model seed 42)
| Part | Rows | Dates | Below 100 | 100 or more |
|---|---|---|---|---|
| Train | 10427 | 2011-01-01 to 2012-03-15 | 4884 | 5543 |
| Validation | 3476 | 2012-03-15 to 2012-08-07 | 1015 | 2461 |
| Test | 3476 | 2012-08-07 to 2012-12-31 | 1111 | 2365 |

## Regression (validation MAE, rentals per hour)
Linear Regression: **114.6**. Median baseline: **199.6**.

## Classifiers (primary metric: recall, chosen before comparing)
| Classifier | Key settings | Recall | Precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | C=1, balanced | 0.892 | 0.971 | Simple, but lowest recall |
| Decision Tree | depth 12, leaf 20 | 0.908 | 0.962 | Readable rules, most false alerts |
| Random Forest | 200 trees, leaf 5 | **0.914** | 0.972 | Fewest missed shortages, larger and less explainable |
| SVM (RBF) | C=1, balanced | 0.895 | 0.987 | Fewest false alerts, misses more |

**Choice:** Random Forest, because it has the highest recall.

## Test results (evaluated once)
- Regression MAE: **116.6** rentals per hour
- Random Forest recall **0.873**, precision **0.968**

| | Predicted no alert | Predicted alert |
|---|---|---|
| Actual below 100 | 1043 | 68 |
| Actual 100 or more | 300 | 2065 |

## Documented checks (Monday, June, clear, not a holiday)
| Hour, temp, humidity | Expected | Actual | Matches Python |
|---|---|---|---|
| 3, 10, 70 | Below cutoff | 4.4 (shown as 4), No alert | Yes |
| 17, 25, 50 | At or above cutoff | 401.5, Arrange extra bicycles | Yes |
| 30, 25, 50 | Rejected | "Hour of day: enter a whole number from 0 to 23." | Not applicable |

## Limitations
Linear Regression can predict negative rentals (the app shows 0), and its average error is larger than the cutoff,
so verify estimates near 100. The classifier missed 300 of 2,365 high-demand test hours.
One city and two years of data.

## Run
    python -m pip install -r requirements.txt
    python train_model.py
    python -m streamlit run app.py

## Screenshots
Add `below.png`, `above.png` and `invalid.png` to a `screenshots/` folder, then keep these lines.

![Below cutoff](screenshots/below.png)
![At or above cutoff](screenshots/above.png)
![Invalid input](screenshots/invalid.png)