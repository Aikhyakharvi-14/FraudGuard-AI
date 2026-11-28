
from pathlib import Path
from io import BytesIO

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import shap
from database import (
    create_table,
    save_prediction,
    get_prediction_history,
    clear_prediction_history
)
create_table()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_model_files():
    model = joblib.load(MODEL_DIR / "final_fraud_detection_model.joblib")
    threshold = joblib.load(MODEL_DIR / "fraud_detection_threshold.joblib")
    feature_columns = joblib.load(MODEL_DIR / "feature_columns.joblib")
    return model, float(threshold), feature_columns


try:
    model, threshold, feature_columns = load_model_files()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# --------------------------------------------------
# RED BLACK WHITE SILVER THEME
# --------------------------------------------------

st.markdown(
    """
    <style>

    /* MAIN BACKGROUND */

    .stApp {
        background: #0A0A0C;
        color: #FFFFFF;
    }

    [data-testid="stHeader"] {
        background: #0A0A0C;
    }

    [data-testid="stSidebar"] {
        background: #111114;
        border-right: 1px solid #37373D;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    /* HEADINGS */

    h1, h2, h3, h4 {
        color: #FFFFFF !important;
        font-weight: 750 !important;
    }

    p, label, span {
        color: #D0D0D5;
    }

    /* HERO SECTION */

    .hero {
        background: linear-gradient(115deg, #19191D, #360B10);
        border: 1px solid #8F171D;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 25px;
        box-shadow: 0 8px 25px rgba(215, 25, 32, 0.12);
    }

    .hero-title {
        color: #FFFFFF;
        font-size: 35px;
        font-weight: 850;
        letter-spacing: 1px;
    }

    .hero-subtitle {
        color: #C3C3C8;
        font-size: 15px;
        margin-top: 8px;
    }

    /* METRIC CARDS */

    .metric-card {
        background: linear-gradient(145deg, #1C1C21, #101014);
        border: 1px solid #55555D;
        border-left: 4px solid #D71920;
        border-radius: 13px;
        padding: 20px;
        min-height: 115px;
    }

    .metric-label {
        color: #B6B6BE;
        font-size: 13px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #FFFFFF;
        font-size: 25px;
        font-weight: 800;
    }

    /* CONTENT CARDS */

    .section-card {
        background: #17171B;
        border: 1px solid #414148;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
    }

    .section-card h3 {
        color: #F0444B !important;
    }

    .section-card p {
        color: #C3C3C8;
    }

    /* STREAMLIT METRICS */

    div[data-testid="stMetric"] {
        background: #17171B;
        border: 1px solid #494950;
        border-left: 3px solid #D71920;
        border-radius: 12px;
        padding: 16px;
    }

    div[data-testid="stMetricLabel"] {
        color: #B6B6BE;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
    }

    /* BUTTONS */

    .stButton > button {
        background: #D71920;
        color: #FFFFFF;
        border: 1px solid #F0444B;
        border-radius: 9px;
        font-weight: 700;
        padding: 10px 18px;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: #A90F17;
        color: #FFFFFF;
        border: 1px solid #FFFFFF;
    }

    .stDownloadButton > button {
        background: #25252B;
        color: #FFFFFF;
        border: 1px solid #A7ADB4;
        border-radius: 9px;
    }

    .stDownloadButton > button:hover {
        background: #D71920;
        color: #FFFFFF;
    }

    /* INPUTS */

    div[data-baseweb="input"] input,
    div[data-baseweb="select"] > div,
    div[data-baseweb="textarea"] textarea {
        background: #202025;
        color: #FFFFFF;
        border-color: #777780;
    }

    /* DATA TABLE */

    [data-testid="stDataFrame"] {
        border: 1px solid #55555D;
        border-radius: 10px;
    }

    /* DIVIDERS */

    hr {
        border-color: #44444B;
    }

    /* SIDEBAR RADIO */

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: #1B1B20;
        border-radius: 8px;
        padding: 8px;
        margin-bottom: 5px;
    }

    /* PROGRESS BAR */

    [data-testid="stProgressBar"] > div > div {
        background: #D71920;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# DISPLAY FUNCTIONS
# --------------------------------------------------

def show_hero(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def make_excel_file(dataframe):
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        dataframe.to_excel(
            writer,
            index=False,
            sheet_name="Fraud Results"
        )

    return output.getvalue()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🛡️ FRAUDGUARD AI")
    st.caption("FINANCIAL SECURITY INTELLIGENCE")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Single Transaction Detection",
            "Bulk CSV Detection",
            "Risk Analytics",
            "Explainable AI (SHAP)",
            "Prediction History",
            "About the Model"

        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.success("MODEL ONLINE")

    st.caption(f"Decision Threshold: {threshold:.2f}")
    st.caption("Random Forest Classifier")

    st.divider()

    st.caption("FRAUDGUARD AI")
    st.caption("MSc Data Science Project")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    show_hero(
        "🛡️ FRAUDGUARD AI",
        "INTELLIGENT FINANCIAL TRANSACTION FRAUD DETECTION AND RISK ANALYTICS"
    )

    st.markdown("## PLATFORM OVERVIEW")

    st.write(
        "FraudGuard AI is a machine learning-powered platform "
        "designed to analyse financial transactions, estimate "
        "fraud probabilities and identify potentially suspicious "
        "financial activities."
    )

    st.markdown("## MODEL PERFORMANCE")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric_card("ML ALGORITHMS", "05")

    with c2:
        show_metric_card("SELECTED MODEL", "Random Forest")

    with c3:
        show_metric_card("FRAUD RECALL", "77.03%")

    with c4:
        show_metric_card("PR-AUC", "81.42%")

    st.markdown("---")
    st.markdown("## PLATFORM MODULES")

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="section-card">
                <h3>🔍 Transaction Detection</h3>
                <p>Evaluate individual financial transactions and
                estimate their fraud probability.</p>
            </div>

            <div class="section-card">
                <h3>📊 Risk Analytics</h3>
                <p>Visualise fraud patterns, risk categories and
                transaction probability distributions.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:

        st.markdown(
            """
            <div class="section-card">
                <h3>📁 Bulk Analysis</h3>
                <p>Analyse multiple financial transactions using
                a CSV dataset.</p>
            </div>

            <div class="section-card">
                <h3>🧠 Explainable AI</h3>
                <p>Understand individual model predictions using
                SHAP feature contribution explanations.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "FraudGuard AI is an academic decision-support prototype. "
        "Model predictions should be reviewed and are not proof of fraud."
    )


# --------------------------------------------------
# SINGLE TRANSACTION DETECTION
# --------------------------------------------------

elif page == "Single Transaction Detection":

    show_hero(
        "🔍 TRANSACTION DETECTION",
        "INDIVIDUAL FINANCIAL TRANSACTION RISK ASSESSMENT"
    )

    st.write(
        "Enter the transaction details and analyse its estimated fraud risk."
    )

    with st.form("single_transaction_form"):

        st.markdown("### TRANSACTION DETAILS")

        c1, c2 = st.columns(2)

        with c1:
            time_value = st.number_input(
                "Time",
                min_value=0.0,
                value=0.0
            )

        with c2:
            amount_value = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0
            )

        st.markdown("### PCA FEATURES")

        feature_values = {}
        feature_grid = st.columns(4)

        for index in range(1, 29):

            with feature_grid[(index - 1) % 4]:

                feature_values[f"V{index}"] = st.number_input(
                    f"V{index}",
                    value=0.0,
                    format="%.6f",
                    key=f"single_v{index}"
                )

        submitted = st.form_submit_button(
            "🔴 ANALYSE TRANSACTION",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Time": time_value,
            **feature_values,
            "Amount": amount_value
        }

        input_df = pd.DataFrame([input_data])
        input_df = input_df.reindex(columns=feature_columns)

        if input_df.isnull().any().any():

            st.error("Input features do not match the model.")

        else:

            probability = model.predict_proba(input_df)[0][1]
            prediction = int(probability >= threshold)

            # Keep the latest single transaction available for SHAP explanation.
            st.session_state["last_single_transaction"] = input_df.copy()
            st.session_state["last_single_probability"] = float(probability)
            st.session_state["last_single_prediction"] = prediction

            st.markdown("---")
            st.markdown("## ANALYSIS RESULT")

            r1, r2 = st.columns(2)

            with r1:
                st.metric(
                    "FRAUD PROBABILITY",
                    f"{probability * 100:.2f}%"
                )

            with r2:

                if prediction == 1:
                    st.error("🚨 POTENTIAL FRAUD DETECTED")
                else:
                    st.success("✓ CLASSIFIED AS LEGITIMATE")

            if probability >= 0.70:
                risk = "HIGH"
            elif probability >= threshold:
                risk = "MEDIUM"
            else:
                risk = "LOW"
            save_prediction(
                amount=amount_value,
                fraud_probability=probability,
                prediction=prediction,
                risk_level=risk
            )

            st.markdown(f"### RISK CATEGORY: {risk}")

            st.progress(float(probability))

            st.caption(
                f"Decision threshold: {threshold:.2f}. "
                "This is a model-estimated probability."
            )


# --------------------------------------------------
# BULK CSV DETECTION
# --------------------------------------------------

elif page == "Bulk CSV Detection":

    show_hero(
        "📁 BULK TRANSACTION ANALYSIS",
        "MULTIPLE TRANSACTION FRAUD DETECTION"
    )

    st.markdown("### UPLOAD DATASET")

    uploaded_file = st.file_uploader(
        "Upload your transaction CSV",
        type=["csv"]
    )

    st.caption(
        "Required columns: Time, V1–V28 and Amount. "
        "Any Class column is ignored."
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            st.markdown("### DATASET PREVIEW")

            st.dataframe(
                uploaded_df.head(),
                use_container_width=True
            )

            if uploaded_df.empty:

                st.error("The uploaded CSV is empty.")

            elif st.button(
                "🔴 ANALYSE ALL TRANSACTIONS",
                use_container_width=True
            ):

                if "Class" in uploaded_df.columns:
                    uploaded_df = uploaded_df.drop(columns=["Class"])

                missing_features = [
                    column for column in feature_columns
                    if column not in uploaded_df.columns
                ]

                if missing_features:

                    st.error(
                        "Missing columns: "
                        + ", ".join(missing_features)
                    )

                else:

                    prediction_df = uploaded_df[feature_columns].copy()

                    for column in feature_columns:

                        prediction_df[column] = pd.to_numeric(
                            prediction_df[column],
                            errors="coerce"
                        )

                    if prediction_df.isnull().any().any():

                        st.error(
                            "The CSV contains missing or non-numeric "
                            "values in the required features."
                        )

                    else:

                        probabilities = model.predict_proba(
                            prediction_df
                        )[:, 1]

                        predictions = (
                            probabilities >= threshold
                        ).astype(int)

                        results_df = uploaded_df.copy()

                        results_df["Fraud Probability"] = probabilities
                        results_df["Prediction"] = predictions

                        results_df["Status"] = results_df[
                            "Prediction"
                        ].map({
                            1: "Fraud",
                            0: "Legitimate"
                        })

                        results_df["Risk Level"] = [
                            "High" if p >= 0.70
                            else "Medium" if p >= threshold
                            else "Low"
                            for p in probabilities
                        ]
                        # Save bulk transaction predictions to SQLite history
                        for amount, probability, prediction, risk in zip(
                            results_df["Amount"],
                            probabilities,
                            predictions,
                            results_df["Risk Level"]
                        ):
                            save_prediction(
                            amount=amount,
                            fraud_probability=probability,
                            prediction=prediction,
                            risk_level=risk
                            )

                        st.session_state["bulk_results"] = results_df

                        fraud_count = int(predictions.sum())
                        legitimate_count = len(predictions) - fraud_count

                        st.success(
                            f"Successfully analysed {len(results_df):,} transactions."
                        )

                        st.markdown("## DETECTION SUMMARY")

                        c1, c2, c3 = st.columns(3)

                        with c1:
                            st.metric(
                                "TOTAL TRANSACTIONS",
                                f"{len(results_df):,}"
                            )

                        with c2:
                            st.metric(
                                "POTENTIAL FRAUD",
                                f"{fraud_count:,}"
                            )

                        with c3:
                            st.metric(
                                "LEGITIMATE",
                                f"{legitimate_count:,}"
                            )

                        st.markdown("## PREDICTION RESULTS")

                        st.dataframe(
                            results_df,
                            use_container_width=True
                        )

                        csv_data = results_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        excel_data = make_excel_file(results_df)

                        d1, d2 = st.columns(2)

                        with d1:

                            st.download_button(
                                "⬇ DOWNLOAD CSV",
                                data=csv_data,
                                file_name="fraud_detection_results.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                        with d2:

                            st.download_button(
                                "⬇ DOWNLOAD EXCEL",
                                data=excel_data,
                                file_name="fraud_detection_results.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )

        except Exception as error:

            st.error(f"CSV processing error: {error}")

    if "bulk_results" in st.session_state:

        st.caption(
            "Analysed transaction results are available in Risk Analytics."
        )


# --------------------------------------------------
# RISK ANALYTICS
# --------------------------------------------------

elif page == "Risk Analytics":

    show_hero(
        "📊 RISK ANALYTICS",
        "FINANCIAL TRANSACTION RISK VISUALISATION"
    )

    if "bulk_results" not in st.session_state:

        st.warning(
            "Please upload and analyse a CSV dataset in Bulk CSV Detection first."
        )

    else:

        results_df = st.session_state["bulk_results"]

        total = len(results_df)
        fraud = int((results_df["Prediction"] == 1).sum())
        legitimate = total - fraud

        fraud_rate = fraud / total * 100 if total else 0

        st.markdown("## RISK SUMMARY")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("TOTAL", f"{total:,}")

        with c2:
            st.metric("POTENTIAL FRAUD", f"{fraud:,}")

        with c3:
            st.metric("LEGITIMATE", f"{legitimate:,}")

        with c4:
            st.metric("FRAUD RATE", f"{fraud_rate:.2f}%")

        st.markdown("---")
        st.markdown("## TRANSACTION CLASSIFICATION")

        left, right = st.columns(2)

        with left:

            status_counts = (
                results_df["Status"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Count")
            )

            fig_pie = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.55,
                title="FRAUD VS LEGITIMATE",
                color="Status",
                color_discrete_map={
                    "Fraud": "#D71920",
                    "Legitimate": "#A7ADB4"
                }
            )

            fig_pie.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111114",
                plot_bgcolor="#111114",
                font_color="#FFFFFF"
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        with right:

            risk_counts = (
                results_df["Risk Level"]
                .value_counts()
                .reindex(["High", "Medium", "Low"], fill_value=0)
                .rename_axis("Risk Level")
                .reset_index(name="Count")
            )

            fig_bar = px.bar(
                risk_counts,
                x="Risk Level",
                y="Count",
                color="Risk Level",
                title="RISK LEVEL DISTRIBUTION",
                color_discrete_map={
                    "High": "#D71920",
                    "Medium": "#A7ADB4",
                    "Low": "#FFFFFF"
                }
            )

            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111114",
                plot_bgcolor="#111114",
                font_color="#FFFFFF",
                showlegend=False
            )

            st.plotly_chart(
                fig_bar,
                use_container_width=True
            )

        st.markdown("## FRAUD PROBABILITY DISTRIBUTION")

        fig_hist = px.histogram(
            results_df,
            x="Fraud Probability",
            color="Status",
            nbins=30,
            title="TRANSACTION FRAUD PROBABILITY",
            color_discrete_map={
                "Fraud": "#D71920",
                "Legitimate": "#A7ADB4"
            }
        )

        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111114",
            plot_bgcolor="#111114",
            font_color="#FFFFFF"
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True
        )

        if "Amount" in results_df.columns:

            st.markdown("## TRANSACTION AMOUNT ANALYSIS")

            fig_amount = px.box(
                results_df,
                x="Status",
                y="Amount",
                color="Status",
                title="TRANSACTION AMOUNT BY STATUS",
                color_discrete_map={
                    "Fraud": "#D71920",
                    "Legitimate": "#A7ADB4"
                }
            )

            fig_amount.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111114",
                plot_bgcolor="#111114",
                font_color="#FFFFFF"
            )

            st.plotly_chart(
                fig_amount,
                use_container_width=True
            )


# --------------------------------------------------
# EXPLAINABLE AI (SHAP)
# --------------------------------------------------

elif page == "Explainable AI (SHAP)":

    show_hero(
        "🧠 EXPLAINABLE AI",
        "UNDERSTAND WHY THE RANDOM FOREST MODEL MADE A PREDICTION"
    )

    st.write(
        "SHAP (SHapley Additive exPlanations) estimates how each input "
        "feature contributes to the model output for an individual transaction. "
        "Positive SHAP values push the model output towards the fraud class; "
        "negative values push it away. These are model contributions, not causes."
    )

    if "last_single_transaction" not in st.session_state:
        st.warning(
            "No individual transaction is available to explain yet. "
            "Open Single Transaction Detection, analyse a transaction, "
            "and then return to this page."
        )
    else:
        explain_df = st.session_state["last_single_transaction"]
        saved_probability = st.session_state.get("last_single_probability", None)
        saved_prediction = st.session_state.get("last_single_prediction", None)

        left, right = st.columns(2)
        with left:
            if saved_probability is not None:
                st.metric("MODEL FRAUD PROBABILITY", f"{saved_probability * 100:.2f}%")
        with right:
            if saved_prediction is not None:
                st.metric(
                    "MODEL CLASSIFICATION",
                    "POTENTIAL FRAUD" if saved_prediction == 1 else "LEGITIMATE"
                )

        st.caption(
            "Explanation is generated for the most recently analysed individual "
            "transaction in this browser session."
        )

        if st.button("🔴 GENERATE SHAP EXPLANATION", use_container_width=True):
            try:
                with st.spinner("Calculating feature contributions..."):
                    @st.cache_resource
                    def load_shap_explainer(_model):
                        return shap.TreeExplainer(_model)

                    explainer = load_shap_explainer(model)
                    raw_shap_values = explainer.shap_values(explain_df)

                    # SHAP output formats vary by SHAP / model version.
                    # Select the fraud-class contributions (class 1).
                    if isinstance(raw_shap_values, list):
                        fraud_shap_values = raw_shap_values[1]
                    else:
                        fraud_shap_values = raw_shap_values

                    import numpy as np
                    fraud_shap_values = np.asarray(fraud_shap_values)

                    if fraud_shap_values.ndim == 3:
                        # Common formats: (rows, features, classes) or
                        # (classes, rows, features).
                        if fraud_shap_values.shape[-1] == 2:
                            fraud_shap_values = fraud_shap_values[:, :, 1]
                        elif fraud_shap_values.shape[0] == 2:
                            fraud_shap_values = fraud_shap_values[1, :, :]

                    fraud_shap_values = fraud_shap_values.reshape(
                        len(explain_df), -1
                    )[0]

                    expected_value = np.asarray(explainer.expected_value)
                    if expected_value.ndim == 0:
                        base_value = float(expected_value)
                    else:
                        base_value = float(expected_value.reshape(-1)[-1])

                    explanation = shap.Explanation(
                        values=fraud_shap_values,
                        base_values=base_value,
                        data=explain_df.iloc[0].to_numpy(),
                        feature_names=list(feature_columns)
                    )

                    st.session_state["latest_shap_explanation"] = explanation

                st.success("SHAP explanation generated successfully.")

            except Exception as error:
                st.error(f"Could not generate the SHAP explanation: {error}")

        if "latest_shap_explanation" in st.session_state:
            explanation = st.session_state["latest_shap_explanation"]

            st.markdown("---")
            st.markdown("## INDIVIDUAL TRANSACTION EXPLANATION")
            st.write(
                "The waterfall chart starts from the model's expected output "
                "and shows how each feature moves the output for this transaction."
            )

            try:
                import matplotlib.pyplot as plt

                figure = plt.figure()
                shap.plots.waterfall(explanation, max_display=12, show=False)
                st.pyplot(plt.gcf(), clear_figure=True)
                plt.close("all")
            except Exception as error:
                st.error(f"Could not display the SHAP waterfall chart: {error}")

            st.markdown("## TOP FEATURE CONTRIBUTIONS")
            contribution_df = pd.DataFrame({
                "Feature": list(feature_columns),
                "SHAP Contribution": explanation.values
            })
            contribution_df["Direction"] = contribution_df[
                "SHAP Contribution"
            ].apply(
                lambda value: "Pushes towards fraud"
                if value > 0 else "Pushes away from fraud"
                if value < 0 else "No contribution"
            )
            contribution_df["Absolute Contribution"] = (
                contribution_df["SHAP Contribution"].abs()
            )
            contribution_df = contribution_df.sort_values(
                "Absolute Contribution", ascending=False
            ).drop(columns=["Absolute Contribution"])

            st.dataframe(
                contribution_df.head(12).style.format(
                    {"SHAP Contribution": "{:.6f}"}
                ),
                use_container_width=True,
                hide_index=True
            )

    st.info(
        "Important: V1–V28 are anonymised PCA-transformed features. "
        "SHAP explains how these model inputs influenced the prediction; "
        "it does not reveal direct banking meanings or prove causation."
    )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    show_hero(
        "📜 PREDICTION HISTORY",
        "REVIEW PREVIOUSLY ANALYSED FINANCIAL TRANSACTIONS"
    )

    st.write(
        "View and download individual transaction predictions "
        "previously saved by FraudGuard AI."
    )

    history = get_prediction_history()

    if not history:
        st.info(
            "No prediction history is available yet. "
            "Analyse a transaction in Single Transaction Detection first."
        )

    else:
        history_df = pd.DataFrame(
            history,
            columns=[
                "ID",
                "Date and Time",
                "Amount",
                "Fraud Probability",
                "Prediction",
                "Risk Level"
            ]
        )

        history_df["Status"] = history_df["Prediction"].map({
            1: "Potential Fraud",
            0: "Legitimate"
        })

        st.markdown("## HISTORY SUMMARY")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("TOTAL ANALYSED", len(history_df))

        with c2:
            st.metric(
                "POTENTIAL FRAUD",
                int((history_df["Prediction"] == 1).sum())
            )

        with c3:
            st.metric(
                "LEGITIMATE",
                int((history_df["Prediction"] == 0).sum())
            )

        st.markdown("---")
        st.markdown("## SEARCH AND FILTER")

        search = st.text_input(
            "Search by status or risk level",
            placeholder="Example: Fraud, High, Low"
        )

        filtered_df = history_df.copy()

        if search:
            mask = (
                filtered_df["Status"].str.contains(
                    search, case=False, na=False
                )
                | filtered_df["Risk Level"].str.contains(
                    search, case=False, na=False
                )
            )
            filtered_df = filtered_df[mask]

        st.markdown("## SAVED TRANSACTIONS")
        if st.button("🗑️ CLEAR ALL HISTORY"):
            clear_prediction_history()
            st.success("Prediction history cleared successfully.")
            st.rerun()

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        excel_data = make_excel_file(filtered_df)

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "⬇ DOWNLOAD HISTORY CSV",
                data=csv_data,
                file_name="fraudguard_prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        with d2:
            st.download_button(
                "⬇ DOWNLOAD HISTORY EXCEL",
                data=excel_data,
                file_name="fraudguard_prediction_history.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

# --------------------------------------------------
# ABOUT THE MODEL
# --------------------------------------------------

elif page == "About the Model":

    show_hero(
        "🤖 MODEL INTELLIGENCE",
        "MACHINE LEARNING METHODOLOGY AND EVALUATION"
    )

    st.markdown("## ALGORITHMS DEVELOPED")

    st.write(
        "Five machine learning algorithms were explored during "
        "the development of FraudGuard AI."
    )

    for algorithm in [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
        "Isolation Forest"
    ]:

        st.markdown(f"- {algorithm}")

    st.markdown("---")
    st.markdown("## FINAL RANDOM FOREST PERFORMANCE")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("PRECISION", "81.43%")

    with c2:
        st.metric("RECALL", "77.03%")

    with c3:
        st.metric("F1-SCORE", "79.17%")

    c4, c5, c6 = st.columns(3)

    with c4:
        st.metric("ROC-AUC", "98.81%")

    with c5:
        st.metric("PR-AUC", "81.42%")

    with c6:
        st.metric("THRESHOLD", f"{threshold:.2f}")

    st.markdown("---")
    st.markdown("## CONFUSION MATRIX")

    confusion_data = pd.DataFrame(
        [
            ["True Negative", 56659],
            ["False Positive", 13],
            ["False Negative", 17],
            ["True Positive", 57]
        ],
        columns=["Metric", "Count"]
    )

    st.dataframe(
        confusion_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("## TECHNOLOGY STACK")

    st.write(
        "Python, Pandas, NumPy, Scikit-learn, XGBoost, "
        "imbalanced-learn, SHAP, Streamlit, Plotly, "
        "Matplotlib, Seaborn, Joblib and Jupyter Notebook."
    )

    st.markdown("## EXPLAINABLE AI")

    st.write(
        "SHAP was used to analyse feature contributions to model "
        "predictions. V1–V28 are PCA-transformed features and "
        "should not be interpreted as direct banking variables."
    )

    st.info(
        "FraudGuard AI is an academic decision-support prototype. "
        "Predictions are model estimates, not proof of fraudulent activity."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#A7ADB4;
        padding:15px;
        letter-spacing:1px;
    ">
        🛡️ FRAUDGUARD AI
        <br>
        INTELLIGENT FINANCIAL FRAUD DETECTION
        <br>
        MSc DATA SCIENCE PROJECT
    </div>
    """,
    unsafe_allow_html=True
)
