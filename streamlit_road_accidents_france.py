import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

OUT = Path("step3_outputs")
st.set_page_config(page_title="Streamlit Road Accidents in France", layout="wide")


@st.cache_data
def read_csv(name, **kw):
    return pd.read_csv(OUT / name, **kw)


@st.cache_data
def read_json(name):
    return json.loads((OUT / name).read_text())


@st.cache_resource
def load_model():
    return joblib.load(OUT / "selected_pipeline.joblib")


frozen = read_json("frozen_selection.json")
threshold = frozen["threshold"]

PAGES = {}


def page(name):
    def register(fn):
        PAGES[name] = fn
        return fn
    return register


@page("Overview")
def tab_overview():
    st.subheader("Summary")
    st.write("A model scores each recorded road user from four facts (age group, role, road "
             "category, road surface) for the risk of being killed or hospitalised. "
             "It was fitted on 2019-2023, selected on 2024, and evaluated once on 2025.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Chosen model", frozen["model"])
    c2.metric("Cut-off", f"{threshold:.2f}")
    c3.metric("2024 validation AP", f"{frozen['validation_metrics_at_threshold']['AP']:.3f}")

    st.subheader("Frozen model: 2024 validation versus 2025 final")
    val = frozen["validation_metrics_at_threshold"]
    fin = read_csv("final_2025_metrics.csv")
    fin = fin.iloc[(fin["threshold"] - threshold).abs().argmin()]
    keys = ["AP", "ROC_AUC", "recall", "precision", "F2", "balanced_accuracy", "Brier", "log_loss"]
    st.dataframe(pd.DataFrame({
        "Metric": keys,
        "2024 validation": [round(float(val[k]), 4) for k in keys],
        "2025 final": [round(float(fin[k]), 4) for k in keys],
    }), hide_index=True)
    st.markdown(
        "- The model ranks severe cases better than chance (AP about 0.32 against 0.18 for a no-skill model), "
        "but discrimination stays modest.\n"
        "- At the cut-off of 0.10 it catches about 85% of severe cases and flags about two thirds of all records.\n"
        "- Performance held up out of time: a small drop in AP and probability quality, stable recall and precision.")


@page("Research questions")
def tab_questions():
    st.subheader("Aim")
    st.write("Predict the recorded severity of a road user in French road accidents "
             "(severe = killed or hospitalised) from four prepared features, and test "
             "whether that holds up in a later year.")
    st.subheader("Questions")
    st.markdown(
        "1. **Signal.** Do age group, road-user role, road category and road surface separate severe from "
        "non-severe outcomes better than chance?\n"
        "2. **Complexity.** Do bagging, boosting or a neural network improve on logistic regression "
        "and a shallow tree?\n"
        "3. **Stability.** Does a model fitted on 2019-2023 and chosen on 2024 hold up on 2025?\n"
        "4. **Trade-off.** What do recall and precision look like at different cut-offs?\n"
        "5. **Reliance and data quality.** Which inputs does the model use, and what happens when age "
        "is removed or unknown?")
    st.subheader("Descriptive questions in the preparation stage")
    st.markdown(
        "- How are recorded severity outcomes distributed across 2019-2025?\n"
        "- How does the severe-outcome percentage differ by age group, role, road category and road surface, "
        "and do those patterns hold within each year?")
    st.subheader("Scope")
    st.write("The target is conditional severity among recorded road users. It is not accident occurrence, "
             "causal estimation or geographic risk-zone scoring. The broader weather and GPS risk-zone score "
             "needs new source joins, an availability audit and a revised evaluation protocol.")
    st.caption("Prediction context: a recorded road user whose age band, role and road setting are known "
               "but whose severity is withheld. ")


@page("Data and preprocessing")
def tab_data():
    st.subheader("From raw data to the modelling table")
    flow = pd.DataFrame({
        "Step": [
            "Annual road-user files 2019-2025, each merged with location by accident ID (left, many-to-one)",
            "Records with unrecognised severity removed",
            "Known-severity records used for modelling",
            "Of which severe (killed or hospitalised)",
        ],
        "Records": [871534, 419, 871115, 157376],
        "Share": ["100%", "0.05%", "99.95%", "18.07% of known severity"],
    })
    st.dataframe(flow, hide_index=True)
    st.caption("Checks stop the run if any source row is lost or any accident ID repeats in the location table. "
               "All 871,534 rows were kept and none lacked a location. The data hold 382,721 distinct "
               "year-accident combinations. Unknown severity is never treated as non-severe.")

    years = pd.DataFrame({
        "year": [2019, 2020, 2021, 2022, 2023, 2024, 2025],
        "road_users": [132977, 105295, 129248, 126662, 125789, 125187, 126376],
        "accidents": [58840, 47744, 56518, 55302, 54822, 54402, 55093],
        "unknown_severity": [0, 0, 60, 241, 118, 0, 0],
    })
    st.dataframe(years, hide_index=True)

    st.subheader("Target and features")
    st.write("Severity codes: 1 uninjured, 2 killed, 3 hospitalised injury, 4 slight injury. "
             "Severe = code 2 or 3. ")
    feats = pd.DataFrame({
        "Feature": ["Age group", "Road-user role", "Road category", "Road surface"],
        "Construction": [
            "Accident year minus birth year (calendar-year approximation); valid 0-110; groups 0-17, 18-24, 25-44, 45-64, 65+",
            "Driver, passenger, pedestrian",
            "Motorway, national, departmental, communal, outside public network, public car park, "
            "urban metropolitan, other",
            "Normal, wet, puddles, flooded, snow, mud, ice, oil/grease, other",
        ],
        "Unknown handling": [
            "Explicit Unknown category",
            "Unknown category",
            "Unknown / conflicting category",
            "Unknown / conflicting category",
        ],
    })
    st.dataframe(feats, hide_index=True)

    st.subheader("Data-quality decisions")
    with st.expander("Unavailable age", expanded=True):
        st.markdown(
            "- Age is unavailable for 13,776 of 871,534 records (1.58%). In 2019-2020, 191 records fail the 0-110 "
            "screen. In 2021-2025, birth year is missing.\n"
            "- Unavailability depends strongly on outcome, so it is not random:")
        st.dataframe(pd.DataFrame({
            "Severity": ["Uninjured", "Slight injury", "Hospitalised injury", "Killed", "Unknown severity"],
            "Records": [366950, 346789, 133984, 23392, 419],
            "Age unavailable": [13285, 61, 12, 0, 418],
            "Share": ["3.62%", "0.02%", "0.01%", "0.00%", "99.76%"],
        }), hide_index=True)
        st.markdown(
            "- Decision: keep an explicit Unknown category. Do not impute, do not set age to zero, "
            "do not infer it from severity.\n"
            "- The model can therefore learn that unknown age means low severity. This is a recording pattern, "
            "not evidence that those people are safer. The reason for the pattern is unresolved.")
    with st.expander("Repeated identical rows"):
        st.markdown(
            "- 2019 has 187 records in 86 groups of identical rows, and 2020 has 112 in 49 groups. "
            "The files have no person identifier.\n"
            "- Hypothetically keeping one row per group changes annual severe percentages by under 0.01 points "
            "(18.3159 to 18.3246 in 2019, 18.5716 to 18.5799 in 2020).\n"
            "- Decision: keep all rows, because identical attributes do not prove the same person.")
    with st.expander("Other unavailable or conflicting values"):
        st.markdown(
            "- Road surface unavailable or conflicting: 1,929 records (0.22%). Road category: 2 records.\n"
            "- Both stay visible as explicit categories.")

    st.subheader("Descriptive findings before modelling")
    st.dataframe(pd.DataFrame({
        "Outcome": ["Uninjured", "Slight injury", "Hospitalised injury", "Killed"],
        "Records": [366950, 346789, 133984, 23392],
        "Percent": [42.12, 39.81, 15.38, 2.69],
    }), hide_index=True)
    st.dataframe(pd.DataFrame({
        "Comparison (unadjusted)": ["65+ minus 25-44", "Departmental minus communal road",
                                    "Pedestrian minus driver", "Wet minus normal surface",
                                    "Passenger minus driver"],
        "Range across 2019-2025 (points)": ["13.76 to 14.73", "13.00 to 15.89", "15.39 to 16.97",
                                            "-1.55 to -1.00", "-0.75 to 0.10"],
        "Same direction every year": ["Yes", "Yes", "Yes", "Yes", "No"],
    }), hide_index=True)
    st.caption("These are descriptive comparisons among recorded road users. They do not show causes, "
               "significance or risk per journey. The wet-surface result does not show that wet roads are safer.")

    st.subheader("Chronological split")
    st.dataframe(read_csv("development_validation_counts.csv"), hide_index=True)
    st.markdown(
        "- Development 2019-2023, validation 2024 (model and cut-off choice), final 2025. Year defines the "
        "partitions.\n"
        "- Each accident stays in one partition, checked by an assertion.\n"
        "- Tuning uses expanding folds inside 2019-2023: train 2019-2021 and score 2022, then train 2019-2022 "
        "and score 2023. Encoders are fitted inside each fold.\n"
        "- Seed 42; Python 3.13.5, scikit-learn 1.6.1, pandas 2.2.3.")
    st.caption("2025 was explored descriptively before the final evaluation, so it is held out from fitting "
               "and selection but is not an untouched external test.")


@page("Model comparison")
def tab_models():
    st.subheader("All models on the 2024 validation year")
    m = read_csv("all_model_validation.csv").sort_values("AP", ascending=False)
    st.dataframe(m[["model", "AP", "ROC_AUC", "Brier", "log_loss", "fit_predict_seconds"]].round(4),
                 hide_index=True)
    st.bar_chart(m.set_index("model")["AP"])
    st.caption("AP = average precision. The dummy models (about 0.18, the severe share) show what no skill "
               "looks like. Accuracy is not used for ranking because predicting nobody severe already scores 82%.")


@page("Model selection")
def tab_selection():
    st.subheader("Candidates")
    st.dataframe(pd.DataFrame({
        "Model": ["Dummy (majority, prior)", "Logistic regression", "Shallow tree", "Tuned logistic",
                  "Tuned tree", "Random forest", "Histogram gradient boosting", "Neural network (MLP)"],
        "Setting": [
            "Ignore the inputs; a model must beat them",
            "Interpretable linear baseline, max_iter 500",
            "max_depth 5, min_samples_leaf 100",
            "Random search, 6 combinations, 2 folds; best C = 0.01, no class weight",
            "Random search, 6 combinations, 2 folds; best depth None, min leaf 100",
            "Bagging: 150 trees, max_depth 14, min_samples_leaf 100",
            "Boosting: 150 iterations, 15 leaves, learning rate 0.08, L2 = 1",
            "Layers 64-32-16, alpha 0.01, batch 1024, fixed 40 epochs",
        ]}), hide_index=True)
    st.dataframe(pd.DataFrame({
        "Tuned model": ["Tuned logistic", "Tuned tree"],
        "Cross-validated AP (2022-2023)": [0.2980, 0.3178],
        "2024 validation AP": [0.2980, 0.3164],
    }), hide_index=True)

    m = read_csv("all_model_validation.csv").set_index("model")
    ratio = m.loc["deep_MLP", "fit_predict_seconds"] / m.loc["hist_boosting", "fit_predict_seconds"]
    st.subheader("Why boosting")
    st.markdown(
        "- **Accuracy is effectively tied.** The neural network leads by 0.0005 AP (0.3184 vs 0.3179). "
        "Boosting, the tuned tree, the forest and the network are within 0.003 AP of each other.\n"
        "- **Slightly better probabilities.** Lower Brier loss (0.1376 vs 0.1377) and log loss (0.4380 vs 0.4383).\n"
        f"- **Faster.** About {ratio:.0f} times quicker to fit and score in the saved run. Absolute times vary by machine and run.\n"
        "- **Converged.** The network hit its 40-epoch limit with a convergence warning. The longer 100-epoch check "
        "was not run, so its score is provisional.\n"
        "- **Honest framing.** The choice rests on loss, speed and convergence, not on an accuracy advantage.")
    st.caption("The highest-AP model (neural network) was overridden manually, and the reasons were written "
               "down before the 2025 results were opened.")

    st.subheader("Does complexity help?")
    st.write("Relative to logistic regression (AP 0.2984), the tuned tree gains 0.018, the forest 0.017, "
             "boosting 0.0195 and the network 0.020. That is a small gain with four features, and a tuned tree "
             "already captures nearly all of it.")

    st.subheader("Freeze protocol")
    st.markdown(
        "1. Choose the model on 2024 AP, then the cut-off that maximises 2024 F2 on a 0.01-0.99 grid.\n"
        "2. Keep the model trained on 2019-2023. Do not refit on 2024, so the score-to-cut-off link stays fixed.\n"
        "3. Save the model, its hash and the written rationale before the 2025 gate opens.\n"
        "4. Run 2025 once. Later changes are labelled exploratory.")
    st.caption("F2 counts a missed severe case as worse than a false alarm. It is an illustration, "
               "not a stakeholder cost function.")


@page("Choosing the cut-off")
def tab_cutoff():
    st.subheader("Moving the cut-off changes who gets flagged")
    grid = read_csv("validation_thresholds.csv")
    t = st.slider("Cut-off", 0.01, 0.99, float(round(threshold, 2)), 0.01)
    row = grid.iloc[(grid["threshold"] - t).abs().argmin()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Recall (severe cases caught)", f"{row['recall']:.1%}")
    c2.metric("Precision (flagged that are severe)", f"{row['precision']:.1%}")
    c3.metric("F2 score", f"{row['F2']:.3f}")
    st.line_chart(grid.set_index("threshold")[["precision", "recall", "F2"]])
    st.caption("Precision shows 0 above about 0.74 because nobody is flagged there.")
    st.image(str(OUT / "validation_confusion.png"), width=450,
             caption="2024 validation confusion matrix at the chosen cut-off")
    st.markdown(
        "- Only about 18% of records are severe and the scores are modest, so at the usual 0.50 cut-off "
        "recall is only 3.2%.\n"
        "- The 0.10 cut-off gave the best F2 on 2024: recall 84.4%, precision 23.0%. It catches most severe cases "
        "but flags many non-severe ones.")


@page("2025 test")
def tab_test():
    st.subheader("Evaluation on 2025 with the frozen model and cut-off")
    tbl = read_csv("final_2025_metrics.csv")
    tbl["threshold"] = tbl["threshold"].round(2)
    st.dataframe(tbl.round(4), hide_index=True)
    st.write("95% ranges from redrawing whole accidents 500 times:")
    ci = read_csv("final_accident_bootstrap_intervals.csv", index_col=0).round(3)
    ci.columns = ["Lower", "Upper"]
    st.dataframe(ci)
    st.image(str(OUT / "final_confusion.png"), width=450,
             caption="2025 confusion matrix at the frozen cut-off")
    st.markdown(
        "- AP fell by about 0.002 and ROC AUC by about 0.005. Brier loss rose by about 0.002 and log loss by 0.005. "
        "This is a small drop, mainly in probability quality.\n"
        "- Recall and precision stayed inside the validation range.\n"
        "- The ranges do not cover model selection or recording bias, and calibration was not re-checked on 2025.")
    st.caption("2025 is held out from fitting and selection, but it was explored descriptively first, "
               "so it is not an untouched external test.")


@page("What the model uses")
def tab_features():
    st.subheader("Which inputs the model relies on")
    imp = read_csv("permutation_importance.csv").sort_values("mean_AP_decrease", ascending=False)
    st.bar_chart(imp.set_index("feature")["mean_AP_decrease"])
    st.caption("Drop in AP when one input is shuffled (20,000-record validation sample, 5 repeats). "
               "This shows reliance, not cause.")

    st.subheader("What happens without age")
    age = read_csv("age_sensitivity_validation.csv")[["scenario", "AP", "ROC_AUC", "recall", "precision"]].round(3)
    st.dataframe(age, hide_index=True)
    st.markdown(
        "- Compare AP and ROC AUC. Removing age lowers AP from 0.318 to 0.276 and ROC AUC from 0.683 to 0.654.\n"
        "- Recall and precision for the no-age model use the main model's cut-off, so they are not comparable.\n"
        "- Unknown age has 2,579 validation records and only one severe case, so its row is not interpretable. "
        "The model scores almost all of them below the cut-off.")

    st.subheader("Results by group (validation, cut-off 0.10)")
    sub = read_csv("validation_subgroups.csv")
    st.dataframe(sub[["variable", "group", "n", "severe_n", "AP", "recall", "precision",
                      "balanced_accuracy"]].round(3), hide_index=True)
    st.caption("Pedestrians and ages 65+ have recall near 100% with balanced accuracy near 0.50: the model flags "
               "nearly everyone in those groups. Sparse groups give unstable metrics; these are only diagnostics. ")
             


@page("Try the model")
def tab_try():
    st.subheader("Try the model")
    pipe = load_model()
    names = ["Age group", "Road-user role", "Road category", "Road surface"]
    cats = pipe.named_steps["encode"].categories_
    chosen = {n: st.selectbox(n, list(c)) for n, c in zip(names, cats)}
    score = pipe.predict_proba(pd.DataFrame([chosen]))[0, 1]
    st.metric("Model risk score", f"{score:.2f}")
    st.write("Flagged as severe at the chosen cut-off." if score >= threshold
             else "Not flagged at the chosen cut-off.")
    st.warning("This is the model's score for records with these four features. It is not a personal "
               "risk and does not describe causes.")


@page("Limitations")
def tab_limits():
    st.subheader("Limitations")
    st.markdown(
        "- **Low recall at the usual cut-off.** At a cut-off of 0.5 the model finds very few severe cases. "
        "Its 82% accuracy is misleading, because predicting nobody severe would score about the same.\n"
        "- **Many false alarms at the low cut-off.** At 0.10 the model catches most severe cases, but only "
        "about one in four flagged records is truly severe. The cut-off is a trade-off, not a perfect choice.\n"
        "- **The cut-off is illustrative.** It was chosen by maximising F2, not from real costs. "
        "It should not be treated as the best cut-off for real use.\n"
        "- **The top models are almost tied.** Boosting, the tuned tree and the neural network score within "
        "0.003 AP of each other, so no model is clearly the best on accuracy.\n"
        "- **The neural network did not fully converge.** It reached its 40-epoch limit, so its score is provisional.\n"
        "- **Unknown age cannot be judged.** These records contain only one severe case, "
        "so the model's results for them mean very little.\n"
        "- **Pedestrians and people aged 65+ are almost all flagged.** Recall looks high there, but the model "
        "is simply flagging nearly everyone in those groups, so it does not separate cases well.\n"
        "- **The no-age comparison is not like for like.** It reuses the main cut-off, so compare AP and ROC AUC only. "
        "Recall and precision cannot show whether removing age helps.\n"
        "- **Importance does not mean cause.** Permutation importance shows what the model relies on, "
        "and correlated features can blur it. It does not show that a road category causes severity.\n"
        "- **Only four features.** The model has no weather or location information, so it is not the risk-zone model.\n"
        "- **2025 is not a fully independent test.** All years were looked at during exploration, "
        "so 2025 is held out from fitting and selection, but it is not untouched.\n"
        "- **Overfitting was not checked directly.** Training-set AP was not recorded, "
        "so the small drop in 2025 does not prove the model is free of overfitting.\n"
        "- **Probability quality dropped slightly in 2025.** Brier loss and log loss were a little worse, "
        "and calibration was not re-checked, so the scores should not be called well calibrated for 2025.\n"
        "- **Some 2025 confusion counts are approximate.** A few were derived from rounded rates, "
        "so they should not be quoted as exact counts.")

    st.subheader("What the results do not claim")
    st.markdown(
        "- No suitability for real use and no cost saving, because stakeholder costs were not available.\n"
        "- No risk per journey. The results describe recorded road users, and they show association, not cause.\n"
        "- Annual source provenance and code mappings still need to be verified.")

st.title("Streamlit Road Accidents in France")
st.caption("French road-accident files 2019-2025. Severe = killed or hospitalised. "
           "Four inputs: age group, role, road category, road surface.")
choice = st.sidebar.radio("Section", list(PAGES))
PAGES[choice]()