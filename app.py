import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bicycle demand planner", page_icon="🚲", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;700;800&display=swap');
header,footer{display:none!important}
.stApp{background:radial-gradient(circle at 90% 0%,#332351 0%,#100E1E 55%);font-family:'Bricolage Grotesque',sans-serif}
.block-container{padding:1.2rem 2rem;max-width:1100px}
h1,h2,h3,p,label{font-family:'Bricolage Grotesque',sans-serif;color:#F6CADE}
.hero{background:linear-gradient(110deg,#A479D0,#D585C5 60%,#F6CADE);border-radius:20px;padding:.8rem 1.5rem;margin-bottom:.8rem}
.hero h1,.hero p{color:#100E1E;margin:0;padding:0}
[data-testid="stForm"]{background:#332351cc;border:1px solid #A479D055;border-radius:20px;padding:1.1rem}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="input"] input,[data-baseweb="select"]>div{background:#100E1E}
[data-testid="stFormSubmitButton"] button{width:100%;border:0;border-radius:30px;background:linear-gradient(90deg,#A479D0,#D585C5)}
[data-testid="stFormSubmitButton"] button p{color:#100E1E;font-weight:800}
.card{background:#1a1530;border:1px solid #A479D055;border-radius:20px;padding:1.2rem;text-align:center;box-shadow:0 12px 40px #A479D033}
.gauge{position:relative;width:250px;max-width:100%;aspect-ratio:2/1;margin:auto;overflow:hidden}
.arc{position:absolute;width:100%;aspect-ratio:1;border-radius:50%;-webkit-mask:radial-gradient(closest-side,transparent 74%,#000 75%);mask:radial-gradient(closest-side,transparent 74%,#000 75%)}
.value{margin-top:.4rem;font-size:3.2rem;font-weight:800;line-height:1.1;color:#F6CADE}
.pill{border-radius:30px;padding:.5rem;margin:.8rem 0;font-size:1.5rem;font-weight:800;border:2px solid #A479D0;color:#F6CADE}
.pill.on{background:#F6CADE;border-color:#F6CADE;color:#100E1E}
.card p{margin:.3rem 0}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load("model/models.joblib")

m = load()
cut = m["cutoff"]
st.markdown(f"""<div class="hero"><h1>🚲 Bicycle demand planner</h1>
<p>Should the station get extra bicycles this hour? Available capacity: {cut} rentals.</p></div>""", unsafe_allow_html=True)

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTHS = "January February March April May June July August September October November December".split()
WEATHER = {1: "Clear or partly cloudy", 2: "Mist or cloudy", 3: "Light rain or snow", 4: "Heavy rain, ice or fog"}

left, right = st.columns([1.15, 1], gap="medium")
with left, st.form("inputs"):
    c1, c2 = st.columns(2)
    hr_text = c1.text_input("Hour of day (0 to 23)", placeholder="17")
    day = c2.selectbox("Day of week", DAYS, index=1)
    month = c1.selectbox("Month", MONTHS, index=5)
    weather = c2.selectbox("Forecast weather", list(WEATHER), format_func=WEATHER.get)
    temp_text = c1.text_input("Temperature, °C (-8 to 39)", placeholder="25")
    hum_text = c2.text_input("Humidity, % (1 to 100)", placeholder="50")
    holiday = st.checkbox("Public holiday")
    go = st.form_submit_button("Predict demand")

def gauge(fill, text):
    # half-circle dial; capacity sits at 80% of the sweep
    deg = fill * 180
    mark = "#100E1E" if deg >= 145 else "#F6CADE"
    return (f'<div class="gauge"><div class="arc" style="background:conic-gradient(from 270deg,'
            f'transparent 0deg 143deg,{mark} 143deg 146deg,transparent 146deg),conic-gradient(from 270deg,'
            f'#A479D0 0deg,#D585C5 {deg}deg,#332351 {deg}deg 180deg,transparent 180deg)"></div></div><div class="value">{text}</div>')

def check(text, label, lo, hi, whole=False):
    try:
        v = float(text)
        if not lo <= v <= hi or (whole and v != int(v)):
            raise ValueError
        return int(v) if whole else v
    except ValueError:
        kind = "a whole number" if whole else "a number"
        st.error(f"{label}: enter {kind} from {lo} to {hi}.")

with right:
    row = None
    if go:
        hr = check(hr_text, "Hour of day", 0, 23, True)
        temp = check(temp_text, "Temperature", -8, 39)
        hum = check(hum_text, "Relative humidity", 1, 100)
        if None not in (hr, temp, hum):
            row = pd.DataFrame([{"hr": hr, "weekday": DAYS.index(day), "mnth": MONTHS.index(month) + 1,
                                 "holiday": int(holiday), "weathersit": weather,
                                 "temp_c": temp, "humidity": hum}])[m["features"]]
    if row is None:
        st.markdown(f'<div class="card">{gauge(0, "?")}<p>Fill in the hour, temperature and humidity, '
                    'then select Predict demand.</p></div>', unsafe_allow_html=True)
    else:
        est = float(m["regressor"].predict(row)[0])
        alert = int(m["classifier"].predict(row)[0])
        shown = max(est, 0)
        note = ("<p><b>The two models disagree</b> because they learned different objectives. "
                "Check bookings, stock and the forecast.</p>") if (est >= cut) != bool(alert) else ""
        st.markdown(f'<div class="card">{gauge(min(shown / (cut * 1.25), 1), f"{shown:.0f} rentals")}'
                    f'<p>Linear Regression estimate. The mark on the dial is {cut}.</p>'
                    f'<div class="pill {"on" if alert else ""}">{m["labels"][alert]}</div>'
                    f'<p>Alert decided by {m["classifier_name"]}</p>{note}'
                    '<p style="opacity:.7">Limitation: trained on Washington, D.C. data from 2011 to 2012. '
                    'Local events are not captured.</p></div>', unsafe_allow_html=True)