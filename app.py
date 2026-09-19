import pandas as pd
import streamlit as st
import joblib


# Load model
final_model = joblib.load("final_model_cb_tuned.pkl")
feature_columns = joblib.load("Feature_columns.pkl")


# Page configuration
st.set_page_config(
    page_title="Bank Marketing Campaign Response Prediction",
    page_icon="💬",
    layout="wide"
)


# Side bar inputs
st.sidebar.header("Pre-Campaign Targeting Model")
st.sidebar.caption("This deployment model excludes post-contact features like duration so it reflects real-world customer selection before the call begins.")

age = st.sidebar.slider(
    "Age",
    min_value=18.0,
    max_value=70.5,
    value=40.8,
    step=0.1
)

balance = st.sidebar.number_input(
    "Balance",
    min_value=-1962,
    max_value=3462,
    value=933,
    step=1
)

day = st.sidebar.slider(
    "Day",
    min_value=1,
    max_value=31,
    value=12,
    step=1
)

campaign = st.sidebar.slider(
    "Campaign",
    min_value=1,
    max_value=6,
    value=3,
    step=1
)

pdays = st.sidebar.number_input(
    "Pdays",
    min_value=-1,
    max_value=999,
    value=-1,
    step=1
)

previous = st.sidebar.number_input(
    "Previous",
    min_value=0,
    max_value=7,
    value=0,
    step=1
)

job = st.sidebar.selectbox(
    "Job",
    options=['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed',
             'services', 'student', 'technician', 'unemployed', 'unknown']
)

marital = st.sidebar.selectbox(
    "Marital",
    options=['divorced', 'married', 'single']
)

education = st.sidebar.selectbox(
    "Education",
    options=['primary', 'secondary', 'tertiary', 'unknown']
)


default = st.sidebar.radio(
    "Default",
    options=["no", "yes"]
)

housing = st.sidebar.radio(
    "Housing",
    options=["no", "yes"]
)

loan = st.sidebar.radio(
    "Loan",
    options=["no", "yes"]
)

contact = st.sidebar.selectbox(
    "Contact",
    options=['cellular', 'telephone', 'unknown']
)

month = st.sidebar.selectbox(
    "Month",
    options=['apr', 'aug', 'dec', 'feb', 'jan', 'jul', 'jun', 'mar', 'may', 'nov', 'oct', 'sep']
)

poutcome = st.sidebar.selectbox(
    "Poutcome",
    options=['failure', 'other', 'success', 'unknown']
)

# Default value
prediction = None

# Prediction Button
predict_button = st.sidebar.button("Predict Response")

if predict_button:

    # Create input Data using the exact saved model schema.
    iinput_data = {
        "age": age,
        "balance": balance,
        "day": day,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "job_admin.": 1 if job == 'admin.' else 0,
        "job_blue-collar": 1 if job == 'blue-collar' else 0,
        "job_entrepreneur": 1 if job == 'entrepreneur' else 0,
        "job_housemaid": 1 if job == 'housemaid' else 0,
        "job_management": 1 if job == 'management' else 0,
        "job_retired": 1 if job == 'retired' else 0,
        "job_self-employed": 1 if job == 'self-employed' else 0,
        "job_services": 1 if job == 'services' else 0,
        "job_student": 1 if job == 'student' else 0,
        "job_technician": 1 if job == 'technician' else 0,
        "job_unemployed": 1 if job == 'unemployed' else 0,
        "job_unknown": 1 if job == "unknown" else 0,
        "marital_divorced": 1 if marital == "divorced" else 0,
        "marital_married": 1 if marital == "married" else 0,
        "marital_single": 1 if marital == "single" else 0,
        "education_primary": 1 if education == 'primary' else 0,
        "education_secondary": 1 if education == 'secondary' else 0,
        "education_tertiary": 1 if education == 'tertiary' else 0,
        "education_unknown": 1 if education == 'unknown' else 0,
        "default_no": 1 if default == "no" else 0,
        "default_yes": 1 if default == "yes" else 0,
        "housing_no": 1 if housing == "no" else 0,
        "housing_yes": 1 if housing == "yes" else 0,
        "loan_no": 1 if loan == "no" else 0,
        "loan_yes": 1 if loan == "yes" else 0,
        "contact_cellular": 1 if contact == 'cellular' else 0,
        "contact_telephone": 1 if contact == 'telephone' else 0,
        "contact_unknown": 1 if contact == 'unknown' else 0,
        "month_apr": 1 if month == "apr" else 0,
        "month_aug": 1 if month == "aug" else 0,
        "month_dec": 1 if month == 'dec' else 0,
        "month_feb": 1 if month == 'feb' else 0,
        "month_jan": 1 if month == 'jan' else 0,
        "month_jul": 1 if month == 'jul' else 0,
        "month_jun": 1 if month == 'jun' else 0,
        "month_mar": 1 if month == 'mar' else 0,
        "month_may": 1 if month == 'may' else 0,
        "month_nov": 1 if month == 'nov' else 0,
        "month_oct": 1 if month == 'oct' else 0,
        "month_sep": 1 if month == 'sep' else 0,
        "poutcome_failure": 1 if poutcome == 'failure' else 0,
        "poutcome_other": 1 if poutcome == 'other' else 0,
        "poutcome_success": 1 if poutcome == 'success' else 0,
        "poutcome_unknown": 1 if poutcome == 'unknown' else 0,
    }

    input_df = pd.DataFrame([iinput_data]).reindex(columns=feature_columns, fill_value=0)

    # MODEL PREDICTION & PROBABILITY
    prediction = final_model.predict(input_df)
    probability = final_model.predict_proba(input_df)

    # Convert Prediction to Label
    prediction_label = "Yes" if prediction[0] == 1 else "No"

    # Probability Calculation
    no_response_probability = probability[0][0] * 100
    yes_response_probability = probability[0][1] * 100


# Header
st.title("💬 Bank Marketing Campaign Response Prediction")

st.info("Deployment workflow: pre-campaign targeting model. Post-contact variables such as duration are intentionally excluded to avoid data leakage and match real campaign outreach decisions.")


# Top Section
left, right = st.columns([1.2, 1])

with left:
    st.subheader("Prediction")

    if prediction is not None:

        if prediction_label == "Yes":
            st.success("🟢 YES — Customer Will Respond")
        else:
            st.error("🔴 NO — Customer Will Not Respond")

        st.warning("Model Used: CatBoost (Pre-Campaign)")

        st.caption("Pre-Campaign Model B benchmark: ROC-AUC ≈ 0.803")
        st.subheader("Prediction Probability")

        col1, col2 = st.columns(2)

        with col1:
            st.warning(
                f"**No Response**  \n"
                f"### {no_response_probability:.2f}%"
            )

        with col2:
            st.info(
                f"**Yes Response**  \n"
                f"### {yes_response_probability:.2f}%"
            )

    else:
        st.info(
            "Fill customer details from the sidebar and click Predict Response."
        )

with right:

    st.subheader("Deployed Model")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Deployment Model",
            "CatBoost (Pre-Campaign)"
        )

    with col2:
        st.metric(
            "ROC-AUC",
            "80.32%"
        )

    with col3:
        st.metric(
            "PR-AUC",
            "45.58%"
        )

    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric(
            "Accuracy",
            "83.52%"
        )

    with col5:
        st.metric(
            "Recall",
            "25.75%"
        )

    with col6:
        st.metric(
            "F1-Score",
            "36.29%"
        )
st.divider()

# Selected Customer Response Scenario
st.subheader("Selected Customer Response Scenario")

scenario_df = pd.DataFrame({
    "Features": [
        "Age",
        "Balance",
        "Day",
        "Campaign",
        "Pdays",
        "Previous",
        "Job",
        "Marital",
        "Education",
        "Default",
        "Housing",
        "Loan",
        "Contact",
        "Month",
        "Poutcome"
    ],
    "Value": [
        age,
        balance,
        day,
        campaign,
        pdays,
        previous,
        job,
        marital,
        education,
        default,
        housing,
        loan,
        contact,
        month,
        poutcome
    ]
})

st.dataframe(
    scenario_df,
    width='stretch'
)


# 5-model pre-campaign benchmark
comparison_df = pd.DataFrame({
    "Model": [
        "CatBoost",
        "LightGBM",
        "XGBoost",
        "Random Forest",
        "Logistic Regression"
    ],
    "Precision": [
        0.614344,
        0.626901,
        0.586062,
        0.616500,
        0.649825
    ],
    "Recall": [
        0.257516,
        0.249386,
        0.263944,
        0.233125,
        0.175080
    ],
    "F1-Score": [
        0.362910,
        0.356824,
        0.363968,
        0.338318,
        0.275842
    ],
    "PR-AUC": [
        0.455778,
        0.451555,
        0.431685,
        0.417486,
        0.403950
    ],
    "ROC-AUC": [
        0.803185,
        0.801273,
        0.787370,
        0.780124,
        0.765412
    ]
})

comparison_df = comparison_df.sort_values(
    by="ROC-AUC",
    ascending=False
).reset_index(drop=True)

st.subheader("5-Model Pre-Campaign Benchmark")
st.caption("Updated benchmark: current Model B pre-campaign evaluation")

st.dataframe(
    comparison_df,
    width='stretch',
    hide_index=True
)


# 5-model performance chart
import matplotlib.pyplot as plt

plot_df = comparison_df.copy()
plot_df["ROC-AUC"] = plot_df["ROC-AUC"].astype(float)
plot_df = plot_df.sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))

colors = ['#4338CA'] * len(plot_df)
colors[0] = '#0F766E'

bars = ax.bar(
    plot_df["Model"],
    plot_df["ROC-AUC"],
    color=colors,
    edgecolor='#111827',
    linewidth=1.2,
    width=0.72
)

ax.set_title(
    "Pre-Campaign Model Comparison (ROC-AUC)",
    fontsize=18,
    fontweight='bold',
    color='#111827',
    pad=20
)

ax.set_xlabel("Machine Learning Model", fontsize=12, fontweight='bold')
ax.set_ylabel("ROC-AUC", fontsize=12, fontweight='bold')
ax.grid(axis='y', linestyle='--', linewidth=0.8, alpha=0.25)
ax.set_axisbelow(True)
ax.tick_params(axis='x', rotation=20, labelsize=10)
ax.tick_params(axis='y', labelsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.003,
        f"{height:.3f}",
        ha='center',
        fontsize=10,
        fontweight='bold',
        color='#475569'
    )

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# Final Model Evaluation (CatBoost, pre-campaign)
final_model_df = pd.DataFrame({
    "Model": ["CatBoost (Pre-Campaign)"],
    "Precision": [0.614344],
    "Recall": [0.257516],
    "F1-Score": [0.362910],
    "PR-AUC": [0.455778],
    "ROC-AUC": [0.803185]
})

st.subheader("Final Model Evaluation")
st.dataframe(
    final_model_df,
    width='stretch',
    hide_index=True
)


# Feature Importance Table - Model B
feature_importance_df = pd.DataFrame({
    "Feature": [
        "day",
        "poutcome_success",
        "balance",
        "age",
        "contact_unknown",
        "pdays",
        "campaign",
        "month_apr",
        "housing_yes",
        "month_jun"
    ],
    "Importance": [
        13.183147,
        11.945380,
        7.796249,
        6.514122,
        6.149588,
        5.012282,
        4.998845,
        2.951557,
        2.934057,
        2.461419
    ]
})

st.subheader("Top 10 Model B Feature Importance")
st.caption("Updated feature ranking: current Model B pre-campaign importance profile")

st.dataframe(
    feature_importance_df,
    width='stretch',
    hide_index=True
)



# Top 10 Feature Importance Visualization
import matplotlib.pyplot as plt

top_10 = feature_importance_df.sort_values(by="Importance", ascending=True)

fig, ax = plt.subplots(figsize=(13, 7))

bars = ax.barh(
    top_10["Feature"],
    top_10["Importance"],
    color="#0891B2",
    edgecolor="#164E63",
    linewidth=1.2,
    height=0.68
)

# Title
ax.set_title(
    "Top 10 Feature Importance (Model B)",
    fontsize=18,
    fontweight="bold",
    color="#111827",
    pad=20
)

# Subtitle
ax.text(
    0.5,
    1.02,
    "Higher importance indicates greater contribution to Model B predictions",
    transform=ax.transAxes,
    ha="center",
    fontsize=11,
    color="#64748B",
    style="italic"
)

# Axis Labels
ax.set_xlabel(
    "Importance",
    fontsize=12,
    fontweight="bold",
    color="#374151"
)

ax.set_ylabel(
    "Feature",
    fontsize=12,
    fontweight="bold",
    color="#374151"
)

# Grid
ax.grid(
    axis="x",
    linestyle="--",
    linewidth=0.7,
    alpha=0.22
)

ax.set_axisbelow(True)

# Tick Labels
ax.tick_params(
    axis="x",
    labelsize=10
)

ax.tick_params(
    axis="y",
    labelsize=10.5
)

# Remove unnecessary borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.1)
ax.spines["bottom"].set_linewidth(1.1)

# Value Labels
for bar in bars:

    width = bar.get_width()

    ax.text(
        width + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.3f}",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#334155"
    )

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)