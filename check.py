import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

m = joblib.load("model/models.joblib")
for hr, temp, hum in [("3", "10", "70"), ("17", "25", "50"), ("30", "25", "50")]:
    at = AppTest.from_file("app.py", default_timeout=60).run()
    for box, v in zip(at.text_input, [hr, temp, hum]):
        box.input(v)
    at.button[0].click().run()
    print("\nInput hour, temp, humidity:", hr, temp, hum)
    if at.error:
        print("App:", at.error[0].value)
        continue
    # Widget defaults: Monday, June, clear weather, not a holiday
    row = pd.DataFrame([dict(hr=int(hr), weekday=1, mnth=6, holiday=0, weathersit=1,
                             temp_c=float(temp), humidity=float(hum))])[m["features"]]
    est, alert = m["regressor"].predict(row)[0], m["classifier"].predict(row)[0]
    card = next(x.value for x in at.markdown if 'class="card"' in x.value)
    print("Direct:", est, m["labels"][alert])
    print("App matches:", f"{max(est, 0):.0f} rentals" in card and m["labels"][alert] in card)
