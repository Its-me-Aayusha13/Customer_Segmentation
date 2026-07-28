import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Segmentation System",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "output/Final_Customer_Segmentation.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    st.error("Dataset not found!")
    st.stop()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📋 Navigation")

menu = st.sidebar.selectbox(
    "Select Option",
    [
        "🏠 Home",
        "📂 Dataset",
        "📊 EDA",
        "👥 Customer Segments",
        "💡 Plan Recommendation",
        "🔮 Prediction",
        "📥 Download Results",
        "ℹ About"
    ]
)

# ====================================================
# HOME
# ====================================================

if menu == "🏠 Home":

    st.title("📊 AI-Based Customer Segmentation and Personalized Telecom Plan Recommendation System")

    st.write(
        """
        This application uses **Machine Learning (K-Means Clustering)** to
        segment telecom customers into different groups and recommend suitable
        telecom plans based on customer behaviour.
        """
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📌 Project Overview")

        st.markdown("""
**Dataset**
- IBM Telco Customer Churn Dataset

**Algorithm**
- K-Means Clustering

**Objective**
- Customer Segmentation
- Customer Behaviour Analysis
- Telecom Plan Recommendation
        """)

    with col2:

        st.subheader("📈 Dataset Information")

        st.metric("Rows", df.shape[0])
        st.metric("Columns", df.shape[1])

    st.divider()

    st.subheader("✨ Features")

    st.markdown("""
✅ Customer Segmentation

✅ Cluster Analysis

✅ Telecom Plan Recommendation

✅ Data Visualisation

✅ Download Results

✅ Machine Learning based Prediction
""")

# ====================================================
# DATASET
# ====================================================

elif menu == "📂 Dataset":

    st.title("📂 Dataset")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), width="stretch")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())

    st.divider()

    st.subheader("Column Names")

    st.write(df.columns.tolist())

    st.divider()

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe(), width="stretch")
    # ====================================================
# EDA
# ====================================================

elif menu == "📊 EDA":

    st.title("📊 Exploratory Data Analysis")

    st.write("Visual analysis of customer segmentation results.")

    IMAGE_FOLDER = "Image"

    images = {
        "Elbow Method": "elbow_method.png",
        "Silhouette Analysis": "silhouette_analysis.png",
        "Cluster Distribution": "cluster_distribution.png",
        "PCA Clusters": "pca_clusters.png",
        "Cluster Heatmap": "cluster_heatmap.png",
        "Monthly Charges by Cluster": "monthlycharges_cluster.png",
        "Tenure by Cluster": "tenure_cluster.png",
        "Total Charges by Cluster": "totalcharges_cluster.png",
        "Internet Service Distribution": "internet_segment.png",
        "Recommended Plans": "recommended_plans.png",
        "Pair Plot": "pairplot.png"
    }

    for title, file in images.items():

        image_path = os.path.join(IMAGE_FOLDER, file)

        st.subheader(title)

        if os.path.exists(image_path):
            st.image(image_path, width="stretch")
        else:
            st.warning(f"{file} not found inside Image folder.")

        st.divider()
       



    # ==========================================================
# CUSTOMER SEGMENTS
# ==========================================================

elif menu == "👥 Customer Segments":

    st.title("👥 Customer Segments")

    st.write(
        """
        This section displays the customer segments generated using the
        **K-Means Clustering** algorithm.
        """
    )

    st.divider()

    # ===============================
    # Customer Distribution
    # ===============================

    st.subheader("📊 Customer Distribution")

    segment_count = (
        df["CustomerSegment"]
        .value_counts()
        .reset_index()
    )

    segment_count.columns = [
        "Customer Segment",
        "Number of Customers"
    ]

    st.dataframe(segment_count, width="stretch")


    st.divider()

    # ===============================
    # Select Segment
    # ===============================

    segment = st.selectbox(
        "Select Customer Segment",
        sorted(df["CustomerSegment"].unique())
    )

    segment_df = df[df["CustomerSegment"] == segment]

    st.divider()

    # ===============================
    # Metrics
    # ===============================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customers",
        len(segment_df)
    )

    col2.metric(
        "Avg Tenure",
        round(segment_df["tenure"].mean(), 2)
    )

    col3.metric(
        "Avg Monthly Charges",
        f"${segment_df['MonthlyCharges'].mean():.2f}"
    )

    col4.metric(
        "Avg Total Charges",
        f"${segment_df['TotalCharges'].mean():.2f}"
    )

    st.divider()

    # ===============================
    # Description
    # ===============================

    st.subheader("📖 Segment Description")

    if segment == "High Data Users":

        st.success("""
• Heavy internet users

• Higher monthly charges

• Moderate customer tenure

• Ideal Recommendation:
Unlimited 5G Data + OTT Subscription
""")
    

    elif segment == "Premium Loyal Customers":

        st.success("""
• Long-term loyal customers

• High total spending

• Premium telecom users

• Ideal Recommendation:
Premium Platinum Plan with International Roaming
""")

    elif segment == "Budget Customers":

        st.success("""
• Low monthly spending

• Basic telecom usage

• Prefer affordable plans

• Ideal Recommendation:
Budget Saver Voice + Data Plan
""")

    elif segment == "Standard Customers":

        st.success("""
• Balanced telecom usage

• Moderate monthly charges

• Stable customer profile

• Ideal Recommendation:
Standard Combo Pack
""")

    st.divider()

    # ===============================
    # Customer Records
    # ===============================

    st.subheader("📋 Sample Customers")

    st.dataframe(
    segment_df.head(20),
    width="stretch")


    st.divider()

    # ===============================
    # Numerical Summary
    # ===============================

    st.subheader("📈 Numerical Summary")

    st.dataframe(
    segment_df[
        [
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]
    ].describe(),
    width="stretch"
)

    st.divider()

    # ===============================
    # Recommended Plan
    # ===============================

    st.subheader("💡 Recommended Telecom Plan")

    plan = segment_df["RecommendedPlan"].mode()[0]

    st.success(f"### {plan}")

    st.write(
        "This plan is recommended because it best matches the customer's "
        "spending pattern, tenure, and service usage based on the identified customer segment."
    )
    

    

    # ==========================================================
# PLAN RECOMMENDATION
# ==========================================================

elif menu == "💡 Plan Recommendation":

    st.title("💡 Personalized Telecom Plan Recommendation")

    st.write(
        """
        Based on the customer segment identified using the K-Means clustering
        model, the system recommends the most suitable telecom plan.
        """
    )

    st.divider()

    # Select Customer Segment
    segment = st.selectbox(
        "Select Customer Segment",
        sorted(df["CustomerSegment"].unique()),
        key="plan_segment"
    )

    # Recommendation Details
    recommendations = {

        "High Data Users": {
            "plan": "Unlimited 5G Data + OTT Subscription",
            "benefits": [
                "Unlimited high-speed 5G data",
                "Free OTT subscription",
                "Suitable for video streaming",
                "Ideal for online gaming",
                "Best for heavy internet users"
            ]
        },

        "Premium Loyal Customers": {
            "plan": "Premium Platinum Plan with International Roaming",
            "benefits": [
                "Unlimited calls",
                "International roaming",
                "Priority customer support",
                "Unlimited premium data",
                "Exclusive premium benefits"
            ]
        },

        "Budget Customers": {
            "plan": "Budget Saver Voice + Data Plan",
            "benefits": [
                "Affordable monthly cost",
                "Essential voice calling",
                "Basic internet package",
                "Suitable for light users",
                "Excellent value for money"
            ]
        },

        "Standard Customers": {
            "plan": "Standard Combo Pack",
            "benefits": [
                "Balanced voice and data",
                "Affordable pricing",
                "Daily internet quota",
                "Suitable for average users",
                "Reliable network coverage"
            ]
        }

    }

    plan = recommendations[segment]

    st.divider()

    st.subheader("🎯 Recommended Plan")

    st.success(f"### {plan['plan']}")

    st.divider()

    st.subheader("✨ Plan Benefits")

    for benefit in plan["benefits"]:
        st.write(f"✅ {benefit}")

    st.divider()

    # Customer Count
    customer_count = len(df[df["CustomerSegment"] == segment])

    st.metric(
        "Customers in this Segment",
        customer_count
    )

    st.divider()

    # Sample Customers
    st.subheader("📋 Sample Customers")

    st.dataframe(
    df[df["CustomerSegment"] == segment].head(10),
    width="stretch"
)

    st.divider()

    st.info(
        "This recommendation is generated automatically using "
        "K-Means clustering based on customer behaviour and usage patterns."
    )

    # ==========================================================
# PREDICTION
# ==========================================================

elif menu == "🔮 Prediction":

    st.title("🔮 Customer Segment Prediction")

    st.write(
        """
        Enter the customer details below to predict the customer segment
        and receive a personalized telecom plan recommendation.
        """
    )

    # Load Models
    kmeans = joblib.load("Model/kmeans_model.pkl")
    scaler = joblib.load("Model/scaler.pkl")
    feature_columns = joblib.load("Model/feature_columns.pkl")

    st.divider()

    # -----------------------------
    # User Inputs
    # -----------------------------

    tenure = st.slider("Tenure (Months)", 0, 72, 24)

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1500.0
    )

    st.divider()

    if st.button("Predict Customer Segment"):

        input_df = pd.DataFrame({
            "tenure": [tenure],
            "MonthlyCharges": [monthly],
            "TotalCharges": [total]
        })

        # Add missing columns
        for col in feature_columns:

            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[feature_columns]

        scaled = scaler.transform(input_df)

        cluster = kmeans.predict(scaled)[0]

        # Map cluster to segment
        cluster_map = {
            0: "Budget Customers",
            1: "Premium Loyal Customers",
            2: "High Data Users",
            3: "Standard Customers"
        }

        segment = cluster_map.get(cluster, "Unknown")

        plan_map = {

            "Budget Customers":
            "Budget Saver Voice + Data Plan",

            "Premium Loyal Customers":
            "Premium Platinum Plan with International Roaming",

            "High Data Users":
            "Unlimited 5G Data + OTT Subscription",

            "Standard Customers":
            "Standard Combo Pack"
        }

        st.success(f"### Predicted Segment: {segment}")

        st.write(f"**Cluster ID:** {cluster}")

        st.write(
            "This customer belongs to the above segment based on the entered "
            "tenure, monthly charges, and total charges. The recommended telecom "
            "plan is generated according to the characteristics of the predicted segment."
        )

        st.info(f"### Recommended Plan: {plan_map[segment]}")

# ==========================================================
# DOWNLOAD RESULTS
# ==========================================================

elif menu == "📥 Download Results":

    st.title("📥 Download Results")

    st.write(
        """
        Download the customer segmentation dataset and cluster summary
        generated by the K-Means clustering model.
        """
    )

    st.divider()

    # ===============================
    # Download Final Dataset
    # ===============================

    st.subheader("📄 Final Customer Segmentation Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Final Dataset (CSV)",
        data=csv,
        file_name="Final_Customer_Segmentation.csv",
        mime="text/csv"
    )

    st.divider()

    # ===============================
    # Cluster Summary
    # ===============================

    summary_path = "output/cluster_summary.csv"

    if os.path.exists(summary_path):

        summary_df = pd.read_csv(summary_path)

        st.subheader("📊 Cluster Summary")

        st.dataframe(summary_df, width="stretch")

        summary_csv = summary_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇ Download Cluster Summary",
            data=summary_csv,
            file_name="cluster_summary.csv",
            mime="text/csv"
        )

    else:

        st.warning("Cluster summary file not found.")

    st.divider()

    # ===============================
    # Cluster Centers
    # ===============================

    centers_path = "output/cluster_centers.csv"

    if os.path.exists(centers_path):

        centers_df = pd.read_csv(centers_path)

        st.subheader("📍 Cluster Centers")

        st.dataframe(centers_df, width="stretch")

        centers_csv = centers_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇ Download Cluster Centers",
            data=centers_csv,
            file_name="cluster_centers.csv",
            mime="text/csv"
        )

    else:

        st.warning("Cluster centers file not found.")

    st.divider()

    st.success(
        "All generated results can be downloaded for further analysis and reporting."
    )

    # ==========================================================
# ABOUT
# ==========================================================

elif menu == "ℹ About":

    st.title("ℹ About")

    st.write(
        """
        **AI-Based Customer Segmentation and Personalized Telecom Plan Recommendation System**
        """
    )

    st.divider()

    st.subheader("📌 Project Description")

    st.write(
        """
        This project applies the K-Means Clustering algorithm to segment telecom
        customers based on their usage behaviour. The identified customer
        segments are used to recommend suitable telecom plans, helping service
        providers better understand customer needs and improve decision-making.
        """
    )

    st.divider()

    st.subheader("🎯 Objectives")

    st.markdown("""
- Perform customer segmentation using Machine Learning.
- Analyze customer behaviour patterns.
- Recommend personalized telecom plans.
- Visualize customer segments through EDA.
- Predict customer segments for new customers.
""")

    st.divider()

    st.subheader("🛠 Technologies Used")

    st.markdown("""
- Python
- Streamlit
- Pandas
- Scikit-learn
- K-Means Clustering
- Joblib
- Matplotlib
- Seaborn
""")

    st.divider()

    st.subheader("📂 Dataset")

    st.write(
        "IBM Telco Customer Churn Dataset"
    )

    st.divider()

    st.subheader("👩‍🎓 Developed By")

    st.write("**Aayusha Bashyal**")

    st.write("B.Tech Computer Science and Engineering")

    st.divider()

    st.success(
        "Thank you for using the Customer Segmentation System."
    )