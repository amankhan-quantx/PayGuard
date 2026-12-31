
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
    if "file_id" not in st.session_state:
        st.session_state.file_id = None

    if "results" not in st.session_state:
        st.session_state.results = None

    try:
        file_id = uploaded_file.file_id

        if st.session_state.file_id != file_id:

            uploaded_file.seek(0)

            

            chunks = pd.read_csv(
                uploaded_file,
                chunksize=50000,
                low_memory=False
            )

            required_columns = list(preprocessor.feature_names_in_)

            all_results = []
            approve_count = 0
            review_count = 0
            block_count = 0
            total_rows = 0

            progress = st.progress(0)
            status = st.empty()

            for chunk_number, df in enumerate(chunks):

                if chunk_number == 0:
                    st.session_state.preview = df.head()

                if "TransactionID" in df.columns:
                    transaction_ids = df["TransactionID"].copy()
                else:
                    transaction_ids = pd.Series(
                        range(total_rows, total_rows + len(df))
                    )

                X = df.drop(
                    columns=["isFraud", "TransactionID", "TransactionDT"],
                    errors="ignore"
                )

                missing_columns = [
                    col for col in required_columns
                    if col not in X.columns
                ]

                if missing_columns:
                    st.error(f"Missing required features: {missing_columns}")
                    st.stop()

                X = X[required_columns]

                X_processed = preprocessor.transform(X)
                probabilities = model.predict_proba(X_processed)[:, 1]

                decisions = np.select(
                    [
                        probabilities >= high,
                        probabilities >= low
                    ],
                    ["Block", "Review"],
                    default="Approve"
                )

                approve_count += int((decisions == "Approve").sum())
                review_count += int((decisions == "Review").sum())
                block_count += int((decisions == "Block").sum())

                total_rows += len(df)

                all_results.append(pd.DataFrame({
                    "TransactionID": transaction_ids.to_numpy(),
                    "Fraud Probability": probabilities,
                    "Decision": decisions
                }))

                status.write(f"Processed {total_rows:,} transactions...")

            results = pd.concat(all_results, ignore_index=True)
            st.session_state.file_id = file_id
            st.session_state.results = results
            st.session_state.approve_count = approve_count
            st.session_state.review_count = review_count
            st.session_state.block_count = block_count
            st.session_state.total_rows = total_rows

            progress.progress(100)
            status.write(f"Completed: {total_rows:,} transactions processed.")

        else:
            results = st.session_state.results
            approve_count = st.session_state.approve_count
            review_count = st.session_state.review_count
            block_count = st.session_state.block_count
            total_rows = st.session_state.total_rows
            required_columns = list(preprocessor.feature_names_in_)

        # -----------------------------
        # Results
        # -----------------------------

        st.write("Uploaded data preview")
        st.dataframe(st.session_state.preview)

        st.success("Transaction scoring completed.")


        st.header("Scoring Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric("Approve", approve_count)
        c2.metric("Review", review_count)
        c3.metric("Block", block_count)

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

        selected_index = st.number_input(
            "Select transaction row",
            min_value=0,
            max_value=total_rows - 1,
            value=0,
            step=1
        )

        if st.button("Explain transaction"):

            with st.spinner("Retrieving transaction..."):

                uploaded_file.seek(0)

                selected_df = None
                current_offset = 0

                for chunk in pd.read_csv(
                    uploaded_file,
                    chunksize=50000,
                    low_memory=False
                ):

                    if selected_index < current_offset + len(chunk):

                        local_index = selected_index - current_offset

                        selected_df = chunk.iloc[
                            [local_index]
                        ].copy()

                        break

                    current_offset += len(chunk)

                if selected_df is None:
                    st.error("Transaction not found.")
                    st.stop()

                X_selected = selected_df.drop(
                    columns=[
                        "isFraud",
                        "TransactionID",
                        "TransactionDT"
                    ],
                    errors="ignore"
                )

                X_selected = X_selected[required_columns]

                X_selected_processed = preprocessor.transform(
                    X_selected
                )

            # -----------------------------
            # Calculate SHAP values
            # -----------------------------

            with st.spinner("Calculating SHAP explanation..."):

                explainer = shap.TreeExplainer(model)

                row = X_selected_processed

                shap_values = explainer.shap_values(row)

                if isinstance(shap_values, list):
                    shap_values = shap_values[1]

                values = np.asarray(shap_values)[0]

                feature_names = (
                    preprocessor.get_feature_names_out()
                )

                explanation = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP value": values
                })

                # Map encoded features to original feature names
                def original_feature_name(name):

                    if name.startswith("num__missingindicator_"):
                        return name.replace(
                            "num__missingindicator_", "", 1
                        )

                    if name.startswith("num__"):
                        return name.replace("num__", "", 1)

                    if name.startswith("cat__"):
                        encoded_name = name.replace(
                            "cat__", "", 1
                        )

                        matches = [
                            col for col in required_columns
                            if encoded_name.startswith(f"{col}_")
                        ]

                        if matches:
                            return max(matches, key=len)

                        return encoded_name

                    return name

                explanation["Original Feature"] = (
                    explanation["Feature"].apply(
                        original_feature_name
                    )
                )

                # Combine SHAP values for original features
                explanation = (
                    explanation.groupby(
                        "Original Feature",
                        as_index=False
                    )["SHAP value"].sum()
                )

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

                probability = model.predict_proba(
                    X_selected_processed
                )[0, 1]

                decision = (
                    "Block" if probability >= high
                    else "Review" if probability >= low
                    else "Approve"
                )

                st.metric(
                    "Fraud Probability",
                    f"{probability:.2%}"
                )

                st.write(
                    "Decision:",
                    decision
                )

                st.write(
                    "Top 15 contributing original features"
                )

                st.dataframe(
                    explanation[
                        [
                            "Original Feature",
                            "SHAP value",
                            "Impact"
                        ]
                    ].head(15),
                    use_container_width=True
                )

            uploaded_file.seek(0)

    except Exception as e:
        st.error(f"Error processing transactions: {e}")

else:
    st.info("Upload a transaction CSV to begin scoring.")
