from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CUTOFF, SEED = 100, 42
CATS = ["hr", "weekday", "mnth", "holiday", "weathersit"]
NUMS = ["temp_c", "humidity"]
FEATURES = CATS + NUMS

# 1. Inspect and clean
df = pd.read_csv("data/hour.csv")
df.info()
print(df.isna().sum(), "\nDuplicated rows:", df.duplicated().sum())
before = len(df)
df = df.drop_duplicates().sort_values(["dteday", "hr"]).reset_index(drop=True)
print("Rows before/after:", before, len(df))
print("Weather 4 rows:", (df.weathersit == 4).sum(), "| zero humidity rows:", (df.hum == 0).sum())
# Zero relative humidity is physically implausible: treat as missing, impute from training rows
df["temp_c"] = df.temp * 47 - 8  # UCI hourly scale: t_min=-8, t_max=39
df["humidity"] = (df.hum * 100).mask(df.hum == 0)
df["high"] = (df.cnt >= CUTOFF).astype(int)

# 2. Time-ordered 60/20/20 split
a, b = int(len(df) * .6), int(len(df) * .8)
train, val, test = df[:a], df[a:b], df[b:]
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(name, len(part), part.dteday.iloc[0], part.dteday.iloc[-1], part.high.value_counts().to_dict())
print(train.groupby("hr").cnt.mean().round(1).to_string())

def pipe(model):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATS),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMS)])
    return make_pipeline(prep, model)

# 3. Regression vs median baseline
reg = pipe(LinearRegression()).fit(train[FEATURES], train.cnt)
print("Val MAE model", mean_absolute_error(val.cnt, reg.predict(val[FEATURES])))
print("Val MAE baseline", mean_absolute_error(val.cnt, [train.cnt.median()] * len(val)))

# 4. Classifiers. Primary metric: recall (a missed shortage costs most)
models = {
    "Logistic Regression": LogisticRegression(C=1, max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "SVM (RBF)": SVC(C=1, gamma="scale", class_weight="balanced"),
}
scores, fitted = {}, {}
for name, m in models.items():
    fitted[name] = pipe(m).fit(train[FEATURES], train.high)
    p = fitted[name].predict(val[FEATURES])
    scores[name] = (recall_score(val.high, p), precision_score(val.high, p))
    print(f"{name}: recall {scores[name][0]:.3f} precision {scores[name][1]:.3f}")
best = max(scores, key=scores.get)

# 5. One final test evaluation
p = fitted[best].predict(test[FEATURES])
print("Selected:", best)
print("Test MAE", mean_absolute_error(test.cnt, reg.predict(test[FEATURES])))
print("Test recall", recall_score(test.high, p), "precision", precision_score(test.high, p))
print(confusion_matrix(test.high, p))

Path("model").mkdir(exist_ok=True)
joblib.dump({"regressor": reg, "classifier": fitted[best], "classifier_name": best,
             "features": FEATURES, "cutoff": CUTOFF, "units": "bicycles per hour",
             "labels": {0: "No alert", 1: "Arrange extra bicycles"}}, "model/models.joblib", compress=3)