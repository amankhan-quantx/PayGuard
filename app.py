
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

from pathlib import Path

# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="PayGuard | Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ PayGuard")
st.subheader("Payment Fraud Scoring System")
st.write(
    "Upload transaction data to calculate fraud risk "
    "and receive Approve, Review or Block decisions."
)

# -----------------------------
# Load saved model
# -----------------------------

MODEL_PATH = Path(__file__).parent / "models" / "payguard.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    bundle = load_model()
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    low = bundle["low"]
    high = bundle["high"]

except Exception as e:
    st.error(f"Could not load PayGuard model: {e}")
    st.stop()

# -----------------------------
# Model information
# -----------------------------

col1, col2, col3 = st.columns(3)

col1.metric("Review threshold", f"{low:.4f}")
col2.metric("Block threshold", f"{high:.4f}")
col3.metric("Model", "LightGBM")

st.divider()

# -----------------------------
# Upload transaction data
# -----------------------------

st.header("Transaction Analysis")

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.write("Uploaded data preview")
        st.dataframe(df.head())

        # Remove columns not used by the model
        metadata_columns = [
            "isFraud",
            "TransactionID",
            "TransactionDT"
        ]

        X = df.drop(
            columns=metadata_columns,
            errors="ignore"
        )

        # Match the exact training feature order
        required_columns = list(preprocessor.feature_names_in_)

        missing_columns = [
            col for col in required_columns
            if col not in X.columns
        ]

        if missing_columns:
            st.error(
                f"Missing {len(missing_columns)} required features."
            )
            st.write("Missing columns:", missing_columns)
            st.stop()

        X = X[required_columns]

        # Preprocess and predict
        X_processed = preprocessor.transform(X)

        probabilities = model.predict_proba(
            X_processed
        )[:, 1]

        decisions = np.select(
            [
                probabilities >= high,
                probabilities >= low
            ],
            [
                "Block",
                "Review"
            ],
            default="Approve"
        )

        # Results
        results = pd.DataFrame({
            "Fraud Probability": probabilities,
            "Decision": decisions
        })

        st.success("Transaction scoring completed.")

        st.header("Scoring Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric("Approve", int((decisions == "Approve").sum()))
        c2.metric("Review", int((decisions == "Review").sum()))
        c3.metric("Block", int((decisions == "Block").sum()))

        st.subheader("Transaction Results")

        results_display = results.copy()
        results_display["Fraud Probability"] = (
            results_display["Fraud Probability"] * 100
        ).round(2)

        st.dataframe(
            results_display,
            use_container_width=True
        )

        # Download results
        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download scoring results",
            data=csv_data,
            file_name="payguard_results.csv",
            mime="text/csv"
        )

        # -----------------------------
        # Individual SHAP explanation
        # -----------------------------

        st.divider()
        st.header("Individual Transaction Explanation")

        selected_index = st.selectbox(
            "Select transaction row",
            range(len(X)),
            format_func=lambda i: f"Transaction row {i}"
        )

        if st.button("Explain transaction"):

            with st.spinner("Calculating SHAP explanation..."):

                explainer = shap.TreeExplainer(model)

                row = X_processed[selected_index:selected_index + 1]

                shap_values = explainer.shap_values(row)

                if isinstance(shap_values, list):
                    shap_values = shap_values[1]

                values = np.asarray(shap_values)[0]

                feature_names = preprocessor.get_feature_names_out()

                explanation = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP value": values
                })

                explanation["Impact"] = np.where(
                    explanation["SHAP value"] > 0,
                    "Increases fraud risk",
                    "Decreases fraud risk"
                )

                explanation["Absolute impact"] = (
                    explanation["SHAP value"].abs()
                )

                explanation = explanation.sort_values(
                    "Absolute impact",
                    ascending=False
                )

                probability = probabilities[selected_index]

                st.metric(
                    "Fraud Probability",
                    f"{probability:.2%}"
                )

                st.write(
                    "Decision:",
                    decisions[selected_index]
                )

                st.write("Top 15 contributing features")

                st.dataframe(
                    explanation[
                        ["Feature", "SHAP value", "Impact"]
                    ].head(15),
                    use_container_width=True
                )

    except Exception as e:
        st.error(f"Error processing transactions: {e}")

else:
    st.info("Upload a transaction CSV to begin scoring.")
