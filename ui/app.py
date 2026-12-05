"""Streamlit dashboard for the flood-warning API."""

import datetime as dt
import io
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
if not API_URL.startswith("http"):
    API_URL = f"https://{API_URL}"
TIMEOUT = 90  # free cloud instances may need to wake up

st.set_page_config(page_title="Indus Flood Early Warning", page_icon="🌊", layout="wide")


@st.cache_data(ttl=300, show_spinner=False)
def get(path, **params):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def post(path, payload):
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        st.error(f"API error {response.status_code}: {detail}")
        return None
    return response.json()


def label(reach_id):
    return reach_id.removeprefix("indus_").title()


def show_forecast(result):
    columns = st.columns(4)
    columns[0].metric("Flood warning", "Yes" if result["warning"] else "No")
    columns[1].metric("Highest probability", f"{result['max_probability']:.1%}")
    columns[2].metric("Current discharge", f"{result['current_discharge_m3s']:,.0f} m³/s")
    columns[3].metric("Flood threshold", f"{result['flood_threshold_m3s']:,.0f} m³/s")
    frame = pd.DataFrame(result["forecasts"])
    frame["lead"] = frame.horizon_days.astype(str) + " days"
    bars = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("lead:N", title="Lead time", sort=None),
            y=alt.Y("probability:Q", title="Exceedance probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(
                alt.datum.warning, alt.value("#c2410c"), alt.value("#2563eb")
            ),
            tooltip=["target_date", alt.Tooltip("probability:Q", format=".1%"), "warning"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [result["decision_threshold"]]}))
        .mark_rule(strokeDash=[6, 4], color="#111827")
        .encode(y="y:Q")
    )
    st.altair_chart((bars + rule).properties(height=280), width="stretch")
    st.caption(
        f"Dashed line: decision threshold {result['decision_threshold']:.2f}. "
        f"Model: {result['model'].get('name', result['model'].get('source'))} "
        f"v{result['model'].get('version', '?')} ({result['model'].get('stage', 'local')})."
    )
    table = frame[["horizon_days", "target_date", "probability", "warning", "observed_exceedance"]]
    st.dataframe(
        table.rename(
            columns={
                "horizon_days": "Lead (days)",
                "target_date": "Target date",
                "probability": "Probability",
                "warning": "Warning",
                "observed_exceedance": "Observed exceedance",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def hydrograph(reach_id, issue_date, threshold):
    start = issue_date - dt.timedelta(days=60)
    end = issue_date + dt.timedelta(days=14)
    data = get(f"/reaches/{reach_id}/history", start=str(start), end=str(end))
    frame = pd.DataFrame(data["observations"])
    if frame.empty:
        return
    frame["date"] = pd.to_datetime(frame.date)
    line = alt.Chart(frame).mark_line(color="#2563eb").encode(
        x=alt.X("date:T", title=None), y=alt.Y("discharge:Q", title="Discharge (m³/s)")
    )
    limit = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(color="#c2410c").encode(y="y:Q")
    issue = (
        alt.Chart(pd.DataFrame({"x": [pd.Timestamp(issue_date)]}))
        .mark_rule(strokeDash=[4, 4], color="#111827")
        .encode(x="x:T")
    )
    st.altair_chart((line + limit + issue).properties(height=260), width="stretch")
    st.caption("Red: GloFAS 2-year flood threshold. Dashed: issue date.")


st.title("Indus Flood Early Warning — Sindh & Punjab")
st.write(
    "Probability that daily river discharge exceeds the GloFAS 2-year return-period "
    "threshold 3–7 days ahead."
)

with st.sidebar:
    st.subheader("Service")
    st.code(API_URL, language=None)
    try:
        health = requests.get(f"{API_URL}/health", timeout=TIMEOUT).json()
        if health.get("model_loaded"):
            st.success("API healthy")
            model = health["model"]
            st.write(
                f"**Model:** {model.get('name', model.get('source'))}  \n"
                f"**Version:** {model.get('version', 'local')}  \n"
                f"**Stage:** {model.get('stage', '—')}"
            )
        else:
            st.error(f"Model unavailable: {health.get('error')}")
        st.caption(f"Uptime {health.get('uptime_seconds', 0):,.0f} s")
    except requests.RequestException as error:
        st.error(f"API unreachable: {error}")
        st.stop()
    st.markdown(f"[API docs]({API_URL}/docs) · [Metrics]({API_URL}/metrics)")

reaches = get("/reaches")
reach_ids = [reach["id"] for reach in reaches]
info = {reach["id"]: reach for reach in reaches}

forecast_tab, custom_tab, monitoring_tab = st.tabs(
    ["Forecast", "Your own observations", "Model monitoring"]
)

with forecast_tab:
    left, right = st.columns([1, 3])
    with left:
        reach_id = st.selectbox(
            "River reach",
            reach_ids,
            index=reach_ids.index("indus_kotri") if "indus_kotri" in reach_ids else 0,
            format_func=lambda value: f"{label(value)} ({info[value]['province']})",
        )
        first = dt.date.fromisoformat(info[reach_id]["archive_first_issue_date"])
        last = dt.date.fromisoformat(info[reach_id]["archive_last_issue_date"])
        default = min(max(dt.date(2022, 8, 25), first), last)
        issue_date = st.date_input("Issue date", default, min_value=first, max_value=last)
        run = st.button("Forecast", type="primary", width="stretch")
        st.caption(
            "The archive holds held-out 2022 observations, so the observed outcome can be "
            "compared with each forecast."
        )
    with right:
        if run or "result" not in st.session_state:
            st.session_state.result = post(
                "/predict", {"reach_id": reach_id, "date": str(issue_date)}
            )
        result = st.session_state.result
        if result:
            show_forecast(result)
            hydrograph(
                result["reach_id"],
                dt.date.fromisoformat(result["issue_date"]),
                result["flood_threshold_m3s"],
            )

with custom_tab:
    st.write(
        "Upload at least 31 consecutive days of observations with columns "
        "`date, discharge, rainfall, temperature, soil_moisture` "
        "(discharge in m³/s, rainfall in mm, temperature in kelvin, soil moisture in m³/m³). "
        "The forecast is issued on the last date."
    )
    reach_custom = st.selectbox("River reach", reach_ids, key="custom_reach", format_func=label)
    template = pd.DataFrame(
        get(
            f"/reaches/{reach_custom}/history",
            start=str(dt.date(2022, 7, 1)),
            end=str(dt.date(2022, 7, 31)),
        )["observations"]
    )
    st.download_button(
        "Download a template (July 2022)",
        template.to_csv(index=False),
        file_name=f"{reach_custom}_template.csv",
        mime="text/csv",
    )
    upload = st.file_uploader("Observations CSV", type="csv")
    if upload is not None:
        frame = pd.read_csv(io.BytesIO(upload.getvalue()))
        st.dataframe(frame.tail(5), hide_index=True)
        if st.button("Forecast from upload", type="primary"):
            payload = {
                "reach_id": reach_custom,
                "observations": frame[
                    ["date", "discharge", "rainfall", "temperature", "soil_moisture"]
                ].to_dict(orient="records"),
            }
            result = post("/predict", payload)
            if result:
                show_forecast(result)

with monitoring_tab:
    report = requests.get(f"{API_URL}/monitoring/drift", timeout=TIMEOUT).json()
    columns = st.columns(3)
    columns[0].metric("Issue days in window", report["window"])
    columns[1].metric(
        "Drifted features",
        "—" if report["drift_share"] is None else f"{report['drift_share']:.0%}",
    )
    columns[2].metric("Dataset drift", "Yes" if report["dataset_drift"] else "No")
    if report["status"] == "insufficient_data":
        st.info(
            f"Drift is checked once at least {report['min_samples']} forecasts have been made "
            "since the service started."
        )
    else:
        frame = pd.DataFrame(report["features"]).T.reset_index(names="feature")
        chart = (
            alt.Chart(frame)
            .mark_bar()
            .encode(
                x=alt.X("psi:Q", title="Population stability index"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.condition(alt.datum.drift, alt.value("#c2410c"), alt.value("#2563eb")),
            )
        )
        threshold = (
            alt.Chart(pd.DataFrame({"x": [report["psi_threshold"]]}))
            .mark_rule(strokeDash=[6, 4])
            .encode(x="x:Q")
        )
        st.altair_chart((chart + threshold).properties(height=320), width="stretch")
    st.caption(
        "Recent request inputs are compared with the 2010–2014 training data. When at least "
        f"{report['share_threshold']:.0%} of features exceed PSI {report['psi_threshold']}, the "
        "API dispatches the GitHub Actions retraining workflow"
        + ("." if report["retraining_trigger_configured"] else " (trigger not configured here).")
    )
