import streamlit as st
import joblib
import pandas as pd
import hashlib

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🛡️",
    layout="wide"
)

# Load model
@st.cache_resource
def load_fraudlens_model():
    return joblib.load("models/fraudlens_calibrated_model.pkl")

loaded_package = load_fraudlens_model()
model = loaded_package["model"]
feature_names = loaded_package["feature_names"]
threshold = loaded_package["threshold"]

# Transaction Risk Prediction Function
def predict_transaction_risk(amount, category, hour, day_of_week):

    if amount < 0:
        raise ValueError("Amount cannot be negative.")

    if hour not in range(24):
        raise ValueError("Hour must be between 0 and 23.")

   
    if day_of_week not in range(7):
        raise ValueError("Invalid day of week.")

    valid_categories = [
        feature.replace("category_", "")
        for feature in feature_names
        if feature.startswith("category_")
    ]

    if category not in valid_categories:
        raise ValueError(f"Invalid category: {category}")

    transaction = pd.DataFrame([{
        "amt": amount,
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "is_late_night": int(hour in [22, 23, 0, 1, 2, 3])
    }])

    for feature in feature_names:
        if feature.startswith("category_"):
            transaction[feature] = int(
                feature == f"category_{category}"
            )

    transaction = transaction[feature_names]

    risk_score = model.predict_proba(transaction)[0, 1]

    if risk_score < 0.20:
        risk_level = "Low"
    elif risk_score < 0.50:
        risk_level = "Medium"
    elif risk_score < 0.75:
        risk_level = "High"
    else:
        risk_level = "Critical"

    flagged = risk_score >= threshold

    return {
        "risk_score": round(float(risk_score) * 100, 2),
        "risk_level": risk_level,
        "flag_for_investigation": flagged
    }

# Initialize transaction history
if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []

    # Initialize saved batch IDs
if "saved_batch_ids" not in st.session_state:
    st.session_state.saved_batch_ids = set()

# Header
st.title("🛡️ FraudLens AI")
st.subheader("Explainable Transaction Risk Intelligence")

st.markdown(
    "Analyze transaction details and identify suspicious "
    "transactions requiring further investigation."
)

st.success("FraudLens AI model connected successfully!")

# Model information
col1, col2, col3 = st.columns(3)

col1.metric("Model Status", "Active")
col2.metric("Features Loaded", len(feature_names))
col3.metric("Investigation Threshold", f"{threshold:.0%}")

st.divider()

# Transaction Risk Analyzer
st.header("🔍 Transaction Risk Analyzer")

# Batch Transaction Analysis
st.divider()
st.header("📂 Batch Transaction Analysis")

uploaded_file = st.file_uploader(
    "Upload a transaction CSV file",
    type=["csv"],
    help="Upload a CSV file containing multiple transactions."
)

if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)

    required_columns = ["Amount", "Category", "Hour", "Day"]

    missing_columns = [
        
        column for column in required_columns
        if column not in batch_df.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")

    else:
        st.success(f"File uploaded successfully: {uploaded_file.name}")

        batch_df[required_columns] = batch_df[required_columns].replace(
            r"^\s*$", pd.NA, regex=True
        )

        if batch_df[required_columns].isnull().any().any():
            st.error("CSV contains empty values. Please fill in all required fields.")
            st.stop()

        st.subheader("📄 Uploaded Data Preview")
        st.dataframe(batch_df.head(10), use_container_width=True)

        st.write("Total Rows:", len(batch_df))
        st.success("CSV validation passed!")

        if st.button("🚀 Analyze All Transactions"):
            st.write("Batch analysis started!")

            batch_results = []

            for row_index, row in batch_df.iterrows():

                day_mapping = {
                    "Monday": 0,
                    "Tuesday": 1,
                    "Wednesday": 2,
                    "Thursday": 3,
                    "Friday": 4,
                    "Saturday": 5,
                    "Sunday": 6
                }

                day_name = str(row["Day"]).strip()

                if day_name not in day_mapping:
                    st.error(
                        f"Invalid Day in row {row_index + 1}: {day_name}"
                    )
                    st.stop()


                
                
                try:
                    result = predict_transaction_risk(
                        amount=float(row["Amount"]),
                        category=row["Category"],
                        hour=int(row["Hour"]),
                        day_of_week=day_mapping[row["Day"]]
                    )
                except ValueError as error:
                    st.error(f"Invalid transaction in row {row_index + 1}: {error}")
                    st.stop()

                batch_results.append({
                    "Amount": row["Amount"],
                    "Category": row["Category"],
                    "Hour": row["Hour"],
                    "Day": row["Day"],
                    "Risk Score (%)": round(result["risk_score"], 2),
                    "Risk Level": result["risk_level"],
                    "Flagged": result["flag_for_investigation"]
                })
                    

          

            batch_results_df = pd.DataFrame(batch_results)

            if batch_results_df.empty:
                st.warning("No transactions found in the uploaded CSV file.")
                st.stop()

            # Create a unique ID for the uploaded CSV
            batch_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

            # Save only if this CSV has not been saved before
            if batch_id not in st.session_state.saved_batch_ids:
                for _, row in batch_results_df.iterrows():
                    st.session_state.transaction_history.append({
                        "Amount": row["Amount"],
                        "Category": row["Category"],
                        "Hour": row["Hour"],
                        "Day": row["Day"],
                        "Risk Score (%)": row["Risk Score (%)"],
                        "Risk Level": row["Risk Level"],
                        "Flagged": row["Flagged"]
                    })

                st.session_state.saved_batch_ids.add(batch_id)

            # Batch Summary calculations
            total_transactions = len(batch_results_df)
            flagged_transactions = int(batch_results_df["Flagged"].sum())
            not_flagged_transactions = total_transactions - flagged_transactions

            critical_transactions = int(
                (batch_results_df["Risk Level"] == "Critical").sum()
            )

            average_risk = batch_results_df["Risk Score (%)"].mean()

            col1, col2, col3, col4, col5 = st.columns(5)

            col1.metric(
                "Total Analyzed",
                total_transactions,
                help="Total number of transactions successfully processed."
            )

            col2.metric(
                "Flagged",
                flagged_transactions,
                help="Transactions that meet or exceed the investigation threshold."
            )

            col3.metric(
                "Critical",
                critical_transactions,
                help="Transactions with a predicted risk score of 75% or higher."
            )

            col4.metric(
                "Average Risk",
                f"{average_risk:.2f}%",
                help="Average predicted risk score across all analyzed transactions."
            )

            col5.metric(
                "Not Flagged",
                not_flagged_transactions,
                help="Transactions that are below the investigation threshold."
            )

            st.subheader("📊 Batch Analysis Results")
            st.divider()
            st.caption("Detailed risk predictions for each transaction in the uploaded file.")

            st.dataframe(
                batch_results_df,
                use_container_width=True,
                hide_index=True
            )
    
    
st.write("Enter transaction details below to analyze its risk.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    amount = st.number_input(
        "Transaction Amount ($)",
        min_value=0.01,
        value=100.0,
        step=10.0
    )

    category = st.selectbox(
        "Transaction Category",
        options=[
            feature.replace("category_", "")
            for feature in feature_names
            if feature.startswith("category_")
        ]
    )

with col2:
    hour = st.slider(
        "Transaction Hour",
        min_value=0,
        max_value=23,
        value=12
    )

    day_name = st.selectbox(
        "Day of Week",
        ["Monday", "Tuesday", "Wednesday",
         "Thursday", "Friday", "Saturday", "Sunday"]
    )

day_mapping = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6
}

day_of_week = day_mapping[day_name]

# Prediction button
if st.button("Analyze Transaction Risk", type="primary"):

    # Prepare transaction features
    transaction = pd.DataFrame([{
        "amt": amount,
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "is_late_night": int(hour in [22, 23, 0, 1, 2, 3])
    }])

    # Generate category features
    for feature in feature_names:
        if feature.startswith("category_"):
            transaction[feature] = int(
                feature == f"category_{category}"
            )

    # Match model feature order
    transaction = transaction[feature_names]

    # Predict risk
    risk_score = model.predict_proba(transaction)[0, 1]
    risk_percent = risk_score * 100

    # Risk classification
    if risk_score < 0.20:
        risk_level = "Low"
    elif risk_score < 0.50:
        risk_level = "Medium"
    elif risk_score < 0.75:
        risk_level = "High"
    else:
        risk_level = "Critical"

    flagged = risk_score >= threshold

        # Save transaction to history
    st.session_state.transaction_history.append({
        "Amount": amount,
        "Category": category,
        "Hour": hour,
        "Day": day_name,
        "Risk Score (%)": round(risk_percent, 2),
        "Risk Level": risk_level,
        "Flagged": flagged
    })

    # Results
    st.divider()
    st.subheader("Risk Assessment Results")

    st.caption("Model-generated assessment based on the transaction details provided.")

    result_col1, result_col2, result_col3 = st.columns(3)

    result_col1.metric("Risk Score", f"{risk_percent:.2f}%")
    result_col2.metric("Risk Level", risk_level)
    result_col3.metric(
    "Investigation Status",
    "Flagged" if flagged else "Not Flagged",
    help="Flagged transactions meet or exceed the investigation threshold and should be reviewed."
)

    # Risk meter
    st.progress(float(risk_score))

    if flagged:
        st.warning(
            "⚠️ This transaction has exceeded the investigation "
            "threshold and should be reviewed."
        )
    else:
        st.success(
            "✅ This transaction is below the investigation "
            "threshold."
        )

    st.caption(
    "Risk scores are model predictions, not confirmation of fraud."
    )


# Transaction History
st.divider()
st.header("📋 Transaction History")

history_df = pd.DataFrame(st.session_state.transaction_history)

if not history_df.empty:

    # Dashboard Overview Metrics
    total_transactions = len(history_df)
    flagged_count = int(history_df["Flagged"].sum())
    critical_count = int((history_df["Risk Level"] == "Critical").sum())
    average_risk = history_df["Risk Score (%)"].mean()

    st.subheader("📊 Risk Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Analyzed", total_transactions)
    metric2.metric("Flagged", flagged_count)
    metric3.metric("Critical", critical_count)
    metric4.metric("Average Risk", f"{average_risk:.2f}%")

    # Risk Distribution
    st.subheader("📊 Risk Distribution")

    risk_counts = history_df["Risk Level"].value_counts().reindex(
        ["Low", "Medium", "High", "Critical"],
        fill_value=0
    )

    st.bar_chart(risk_counts, y_label="Number of Transactions")

    # Investigation Status
    st.subheader("🚨 Investigation Status")

    flag_counts = history_df["Flagged"].value_counts().reindex(
        [True, False],
        fill_value=0
    )

    flag_counts.index = ["Flagged", "Not Flagged"]
    st.bar_chart(flag_counts)

    # Filter Transactions
    filter_option = st.selectbox(
        "Filter Transactions",
        ["All", "Flagged Only", "Critical", "High", "Medium", "Low"]
    )

    if filter_option == "Flagged Only":
        filtered_df = history_df[history_df["Flagged"] == True]

    elif filter_option in ["Critical", "High", "Medium", "Low"]:
        filtered_df = history_df[
            history_df["Risk Level"] == filter_option
        ]

    else:
        filtered_df = history_df

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # Export Data
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.subheader("📥 Export Data")
    st.caption("Download your transaction history for offline analysis or reporting.")

    st.download_button(
        label="📥 Download Transaction History (CSV)",
        data=csv_data,
        file_name="fraudlens_transaction_history.csv",
        mime="text/csv"
    )

else:
    st.info("No transactions analyzed yet. Run your first analysis above!")

   


   
    
