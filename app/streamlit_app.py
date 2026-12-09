"""Rain Tomorrow: Streamlit app. Loads saved artifacts only; never retrains."""
import json, pathlib, sys
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import explain as E  # noqa: E402
from data import FEATURES  # noqa: E402

st.set_page_config(page_title="Rain Tomorrow – Explainable ML", layout="wide")


@st.cache_resource
def load():
    art = ROOT / "artifacts"
    return (joblib.load(art / "model.joblib"),
            joblib.load(art / "lime_explainer.joblib"),
            joblib.load(art / "shap_explainer.joblib"),
            json.loads((art / "meta.json").read_text()))


pipe, lime_exp, shap_exp, meta = load()
CAT, NUM = meta["categorical"], meta["numeric"]

st.title("🌧️ Will it rain tomorrow?")
st.caption(f"LightGBM model · test ROC-AUC {meta['test_metrics']['roc_auc']:.3f} · "
           f"explained with LIME and SHAP on the {meta['output_scale']} scale")

# ---------------- input form
with st.form("obs"):
    st.subheader("Today's weather observation")
    row, errors = {}, []
    c = st.columns(4)
    def opts(f):
        return [v for v in CAT[f] if isinstance(v, str)]
    row["Location"] = c[0].selectbox("Location", opts("Location"))
    row["Month"] = c[1].selectbox("Month", range(1, 13), format_func=lambda m: E.MONTH_NAMES[m])
    row["RainToday"] = c[2].selectbox("Rain today?", opts("RainToday"))
    wcols = st.columns(3)
    for i, f in enumerate(["WindGustDir", "WindDir9am", "WindDir3pm"]):
        row[f] = wcols[i].selectbox(f, opts(f) + ["not recorded"], key=f)
    cols = st.columns(4)
    for i, (f, s) in enumerate(NUM.items()):
        box = cols[i % 4]
        missing = box.checkbox(f"{f} not recorded", key=f + "_na") if s["missing_share"] > 0.05 else False
        val = box.number_input(f, value=float(s["median"]), step=0.1, key=f, disabled=missing,
                               help=f"Training range {s['min']} – {s['max']}")
        if missing:
            row[f] = np.nan
        else:
            if not (s["min"] <= val <= s["max"]):
                errors.append(f"{f} = {val} is outside the training range [{s['min']}, {s['max']}].")
            row[f] = val
    submitted = st.form_submit_button("Predict and explain", type="primary")

if not submitted:
    st.stop()
if errors:
    for e in errors:
        st.error(e)
    st.stop()

for f in ["WindGustDir", "WindDir9am", "WindDir3pm"]:
    if row[f] == "not recorded":
        row[f] = np.nan
x = pd.DataFrame([row])[FEATURES]

with st.spinner("Computing LIME and SHAP explanations…"):
    r = E.explain(pipe, lime_exp, shap_exp, x)
L, S, A = r["lime"], r["shap"], r["agreement"]

# ---------------- prediction
p, thr = r["probability"], meta["threshold"]
st.header("Prediction")
m = st.columns(4)
m[0].metric("P(rain tomorrow)", f"{p:.1%}")
m[1].metric("P(no rain)", f"{1 - p:.1%}")
m[2].metric("Decision", "🌧️ Rain" if p >= thr else "☀️ No rain", help=f"Threshold {thr:.3f} (tuned for F1 on validation)")
m[3].metric("Log-odds (raw score)", f"{r['log_odds']:.3f}")

# ---------------- explanations
def bar(values, title):
    df = pd.DataFrame({"feature": FEATURES, "value": values})
    df = df.reindex(df.value.abs().sort_values(ascending=False).index).head(10)
    df["effect"] = np.where(df.value > 0, "towards rain", "towards no rain")
    return alt.Chart(df, title=title).mark_bar().encode(
        x=alt.X("value:Q", title="contribution to log-odds"),
        y=alt.Y("feature:N", sort=None, title=None),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["towards rain", "towards no rain"],
                                                    range=["#2b6cb0", "#dd8a2c"])),
        tooltip=["feature", alt.Tooltip("value:Q", format=".3f")]).properties(height=320)

st.header("Local explanations")
left, right = st.columns(2)
with left:
    st.altair_chart(bar(S["values"], "SHAP (top 10)"), use_container_width=True)
    st.markdown("**SHAP diagnostics** (scale: log-odds)")
    st.table(pd.DataFrame({"value": [S["base_value"], S["reconstructed"], S["model_output"], S["abs_error"]]},
                          index=["Baseline (expected value)", "Reconstructed output (base + ΣSHAP)",
                                 "Model output", "Absolute reconstruction error"]).style.format("{:.3g}"))
with right:
    st.altair_chart(bar(L["weights"], "LIME (top 10)"), use_container_width=True)
    st.markdown("**LIME diagnostics** (scale: log-odds)")
    st.table(pd.DataFrame({"value": [L["r2"], L["model_prediction"], L["surrogate_prediction"]]},
                          index=["Local weighted fidelity (R²)", "Black-box prediction",
                                 "Surrogate prediction"]).style.format("{:.3f}"))
    with st.expander("LIME conditions used"):
        st.write([c for c, w in zip(L["conditions"], L["weights"]) if abs(w) > 0])

# ---------------- agreement
st.header("Do LIME and SHAP agree?")
a = st.columns(3)
a[0].metric("Top-3 agreement", f"{A['top_k_agreement']:.2f}")
a[1].metric("Directional agreement (shared)",
            "n/a" if A["directional_agreement"] is None else f"{A['directional_agreement']:.2f}")
a[2].metric("Spearman rank correlation", f"{A['rank_correlation']:.2f}")
st.write(f"**SHAP top-3:** {', '.join(A['shap_top'])}  \n**LIME top-3:** {', '.join(A['lime_top'])}  \n"
         f"**Shared:** {', '.join(A['shared']) or 'none'}")

# ---------------- plain language
st.header("What does this mean?")
top = sorted(zip(FEATURES, S["values"]), key=lambda t: -abs(t[1]))[:3]
reasons = "; ".join(f"**{f}** pushed the chance {'up' if v > 0 else 'down'}" for f, v in top)
st.markdown(
    f"The model estimates a **{p:.0%} chance of rain tomorrow** at {row['Location']} "
    f"(the average day in the data has about {meta['base_rate']:.0%}). "
    f"The factors that mattered most for this prediction were: {reasons}.")
fid = "high" if L["r2"] >= 0.5 else "moderate" if L["r2"] >= 0.25 else "low"
st.info(
    "**Limitations.** These explanations describe how *the model* reasons, not what physically causes rain. "
    "They show associations learned from 2007–2016 Australian data and may not hold elsewhere. "
    f"LIME fits a simple approximation around this one day; its fit here is {fid} (R² = {L['r2']:.2f}), "
    "so treat its ranking with care when R² is low, and it can change slightly with a different random seed. "
    "SHAP is exact for this tree model but still splits credit among correlated features "
    "(e.g. the 9am and 3pm humidity readings), so a single feature's share should not be over-read. "
    "Missing readings are handled by the model but make the explanation less certain.")