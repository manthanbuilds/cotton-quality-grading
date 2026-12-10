"""Interactive cotton grading demo.   Run locally:  streamlit run streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import config
from src.serve import (PRESETS, RANGES, build_model, predict_grade, top_grade_chance,
                       what_if)

GITHUB_URL = "https://github.com/manthanbuilds/cotton-quality-grading"
GRADE_HINT = {"A": "Premium", "B": "Good", "C": "Standard", "D": "Low"}

st.set_page_config(page_title="Cotton Grading Demo", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Training the model (first load only, a few seconds) ...")
def get_model():
    return build_model()


def load_preset():
    choice = st.session_state.get("preset", "Custom")
    for key, value in PRESETS.get(choice, {}).items():
        st.session_state[key] = value


def sidebar_inputs() -> dict:
    st.sidebar.header("Cotton lot (HVI values)")
    st.sidebar.selectbox("Quick example", ["Custom"] + list(PRESETS), key="preset",
                         on_change=load_preset)
    defaults = PRESETS["Average lot"]
    values = {}
    for col in config.HVI_COLUMNS:
        lo, hi, step = RANGES[col]
        values[col] = st.sidebar.slider(
            config.HVI_LABELS[col], lo, hi, float(defaults[col]), step=step, key=col)
    return values


def predict_tab(model, values):
    proba = predict_grade(model, values)
    best = int(proba.argmax())
    grade = config.GRADES[best]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted grade", f"{grade}  ({GRADE_HINT.get(grade, '')})")
    c2.metric("Confidence in that grade", f"{proba[best]:.0%}")
    c3.metric("Chance of grade A or B", f"{top_grade_chance(proba):.0%}")

    st.subheader("Probability of each grade")
    st.bar_chart(pd.DataFrame({"Probability": proba}, index=config.GRADES))
    st.caption("Grades are ordered: A is best, D is lowest. When probability is spread across "
               "neighbouring grades, the lot sits near a boundary.")

    st.subheader("What would improve this lot?")
    rows = [r for r in what_if(model, values) if r["delta"] > 0.005][:4]
    if rows:
        st.dataframe(pd.DataFrame({
            "Change": [r["change"] for r in rows],
            "New chance of A or B": [f"{r['new_top_chance']:.0%}" for r in rows],
            "Gain": [f"{r['delta'] * 100:+.0f} pts" for r in rows],
        }), hide_index=True)
    else:
        st.info("No single change here improves the odds noticeably.")
    st.caption("Learned from simulated data, so treat this as an illustration of the method.")

    with st.expander("What do these measurements mean?"):
        st.markdown(
            "- **Micronaire**: fibre fineness and maturity. Very low or very high values are "
            "penalised.\n- **Length (UHML)**: longer fibre spins into better yarn.\n"
            "- **Strength**: higher means stronger fibre.\n- **Uniformity / short fibre**: how "
            "even the lengths are.\n- **Rd and +b**: brightness and yellowness of the lint.\n"
            "- **Trash area**: share of the sample covered by leaf and bark bits.")


def models_tab(metrics):
    st.subheader("How the models compare")
    st.write("This app runs the **HVI-only** model. The full project also trains an **image CNN** "
             "and a **fusion network** (photo + HVI). They need PyTorch, which is too heavy "
             "for free hosting, so run them locally with `python run_all.py`.")
    results = config.REPORT_DIR / "results.csv"
    if results.exists():
        st.dataframe(pd.read_csv(results), hide_index=True)
    st.write(f"Live check of this app's model on its held-out test set: "
             f"accuracy **{metrics['Accuracy']:.3f}**, quadratic weighted kappa "
             f"**{metrics['QWK']:.3f}**.")
    for name, caption in [("06_model_comparison.png", "Model comparison"),
                          ("04_sample_images.png", "Simulated sample photos"),
                          ("07_confusion_matrices.png", "Confusion matrices")]:
        path = config.FIG_DIR / name
        if path.exists():
            st.image(str(path), caption=caption)


def about_tab():
    st.subheader("About")
    st.markdown(f"""
**Cotton quality grading** combines two kinds of evidence, like a human classer: a photo of
the sample and instrument (HVI) measurements. This web demo covers the measurement side.

> **Data note:** all data here is **simulated**, because freely available datasets pairing
> photos, HVI values and grades do not exist. These results show that the *pipeline* works,
> not real-world accuracy. Do not use them for buying or selling decisions.

[Source code and full write-up on GitHub]({GITHUB_URL})
""")


def main():
    st.title("🌿 Cotton Quality Grading Demo")
    st.warning("Demo on **simulated data**. It illustrates the method, not real grading accuracy.")
    model, metrics = get_model()
    values = sidebar_inputs()
    tab1, tab2, tab3 = st.tabs(["Grade a lot", "Models and results", "About"])
    with tab1:
        predict_tab(model, values)
    with tab2:
        models_tab(metrics)
    with tab3:
        about_tab()


main()
