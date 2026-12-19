
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="👥",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #183153;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# GENERATE SAMPLE DATASET
# -------------------------------

@st.cache_data
def generate_data():

    np.random.seed(42)

    data = []

    groups = [
        (30, 25, 25, 15),
        (60, 75, 25, 12),
        (85, 30, 20, 10),
        (90, 85, 25, 15)
    ]

    customer_id = 1

    for income_mean, spending_mean, age_mean, count in groups:

        for i in range(count):

            income = np.random.normal(income_mean, 10)
            spending = np.random.normal(spending_mean, 10)
            age = np.random.normal(age_mean, 7)

            data.append({
                "CustomerID": customer_id,
                "Gender": np.random.choice(
                    ["Male", "Female"]
                ),
                "Age": int(np.clip(age, 18, 70)),
                "Annual Income (k$)": round(
                    np.clip(income, 10, 150), 2
                ),
                "Spending Score (1-100)": int(
                    np.clip(spending, 1, 100)
                )
            })

            customer_id += 1

    return pd.DataFrame(data)


# -------------------------------
# TITLE
# -------------------------------

st.title("👥 Customer Segmentation Dashboard")

st.write(
    "Analyze customer behavior and identify "
    "different customer groups using Machine Learning."
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.header("Dashboard Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

else:
    df = generate_data()

required_columns = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "Missing required columns: " +
        ", ".join(missing_columns)
    )
    st.stop()

# Clean data

df = df[required_columns].copy()

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Annual Income (k$)"] = pd.to_numeric(
    df["Annual Income (k$)"], errors="coerce"
)
df["Spending Score (1-100)"] = pd.to_numeric(
    df["Spending Score (1-100)"], errors="coerce"
)

df = df.dropna(
    subset=[
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
)

df = df.drop_duplicates(subset=["CustomerID"])

if len(df) < 4:
    st.error("At least 4 valid customers are required.")
    st.stop()

# -------------------------------
# CLUSTERING
# -------------------------------

st.sidebar.subheader("Clustering Settings")

n_clusters = st.sidebar.slider(
    "Number of Customer Segments",
    min_value=2,
    max_value=min(8, len(df)),
    value=min(4, len(df))
)

features = df[
    ["Annual Income (k$)", "Spending Score (1-100)"]
]

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

model = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(scaled_features)

# -------------------------------
# NAME CUSTOMER SEGMENTS
# -------------------------------

centers = df.groupby("Cluster")[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].mean()

income_median = centers["Annual Income (k$)"].median()
spending_median = centers["Spending Score (1-100)"].median()

def segment_name(row):

    high_income = row["Annual Income (k$)"] >= income_median
    high_spending = row["Spending Score (1-100)"] >= spending_median

    if high_income and high_spending:
        return "Premium Customers"

    elif high_income and not high_spending:
        return "Careful High-Income Customers"

    elif not high_income and high_spending:
        return "Enthusiastic Spenders"

    else:
        return "Budget Customers"

segment_mapping = {
    cluster: segment_name(row)
    for cluster, row in centers.iterrows()
}

df["Segment"] = df["Cluster"].map(segment_mapping)

# -------------------------------
# KPI SECTION
# -------------------------------

st.subheader("📊 Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{len(df):,}"
)

col2.metric(
    "Average Age",
    f"{df['Age'].mean():.1f}"
)

col3.metric(
    "Average Income",
    f"${df['Annual Income (k$)'].mean():.1f}K"
)

col4.metric(
    "Customer Segments",
    n_clusters
)

st.divider()

# -------------------------------
# FILTERS
# -------------------------------

st.subheader("🔎 Filter Customers")

f1, f2 = st.columns(2)

gender_options = ["All"] + sorted(
    df["Gender"].dropna().astype(str).unique().tolist()
)

selected_gender = f1.selectbox(
    "Select Gender",
    gender_options
)

segment_options = ["All"] + sorted(
    df["Segment"].unique().tolist()
)

selected_segment = f2.selectbox(
    "Select Customer Segment",
    segment_options
)

filtered_df = df.copy()

if selected_gender != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == selected_gender
    ]

if selected_segment != "All":
    filtered_df = filtered_df[
        filtered_df["Segment"] == selected_segment
    ]

st.write(f"Showing **{len(filtered_df)}** customers")

st.divider()

# -------------------------------
# VISUALIZATION 1
# -------------------------------

st.subheader("📈 Customer Segmentation Analysis")

left, right = st.columns(2)

with left:

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        data=filtered_df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Segment",
        palette="Set2",
        s=90,
        ax=ax
    )

    ax.set_title("Customer Segments")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")

    ax.legend(
        title="Customer Segment",
        fontsize=8
    )

    st.pyplot(fig)
    plt.close(fig)

with right:

    segment_counts = filtered_df["Segment"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.pie(
        segment_counts.values,
        labels=segment_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Segment Distribution")

    st.pyplot(fig)
    plt.close(fig)

# -------------------------------
# VISUALIZATION 2
# -------------------------------

st.subheader("📊 Customer Insights")

left, right = st.columns(2)

with left:

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=filtered_df,
        x="Segment",
        y="Annual Income (k$)",
        estimator="mean",
        errorbar=None,
        ax=ax
    )

    ax.set_title("Average Income by Segment")
    ax.tick_params(axis="x", rotation=20)

    st.pyplot(fig)
    plt.close(fig)

with right:

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=filtered_df,
        x="Age",
        bins=10,
        kde=True,
        ax=ax
    )

    ax.set_title("Customer Age Distribution")

    st.pyplot(fig)
    plt.close(fig)

# -------------------------------
# CUSTOMER DATA TABLE
# -------------------------------

st.divider()

st.subheader("👤 Customer Details")

st.dataframe(
    filtered_df[
        [
            "CustomerID",
            "Gender",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Segment"
        ]
    ],
    use_container_width=True
)

# -------------------------------
# SEGMENT SUMMARY
# -------------------------------

st.subheader("📋 Segment Summary")

summary = df.groupby("Segment").agg(
    Total_Customers=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Income=("Annual Income (k$)", "mean"),
    Average_Spending=("Spending Score (1-100)", "mean")
).round(2)

st.dataframe(
    summary,
    use_container_width=True
)

# -------------------------------
# BUSINESS RECOMMENDATIONS
# -------------------------------

st.divider()

st.subheader("💡 Business Recommendations")

recommendations = {
    "Premium Customers":
        "Provide loyalty rewards, exclusive offers and premium services.",

    "Careful High-Income Customers":
        "Introduce personalized discounts and special product offers.",

    "Enthusiastic Spenders":
        "Promote new products, bundles and exciting shopping campaigns.",

    "Budget Customers":
        "Provide affordable products, coupons and value-for-money deals."
}

for segment in df["Segment"].unique():

    st.write(
        f"**{segment}:** "
        f"{recommendations[segment]}"
    )

# -------------------------------
# DOWNLOAD DATA
# -------------------------------

st.divider()

st.subheader("⬇️ Download Results")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Segmentation CSV",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)

st.success(
    "Customer Segmentation Analysis Completed Successfully!"
)

st.caption("Developed using Python, Streamlit and K-Means Clustering.")
