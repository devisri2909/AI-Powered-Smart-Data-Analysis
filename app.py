import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from modules import DataCleaner, DataVisualizer, MachineLearningModel
from database import DatabaseConnection


st.set_page_config(
    page_title="Smart Data AI | Analytics Platform",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #F5F7F2;
    --white: #FFFFFF;
    --green: #163C35;
    --emerald: #16866A;
    --light-green: #E6F2EC;
    --gold: #D9A441;
    --text: #24332E;
    --muted: #7A8981;
    --border: #E5EBE5;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--green) !important;
}

p {
    color: var(--muted);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #163C35 0%, #102F29 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] * {
    font-family: 'DM Sans', sans-serif;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #C6D8CE;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 4px 25px 4px;
}

.brand-icon {
    width: 44px;
    height: 44px;
    background: linear-gradient(135deg, #D9A441, #F0CB79);
    border-radius: 13px;
    display: flex;
    justify-content: center;
    align-items: center;
    color: #163C35;
    font-size: 24px;
    font-weight: 800;
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    color: #FFFFFF;
}

.brand-subtitle {
    font-size: 10px;
    color: #AFC8BA;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-top: 3px;
}

.sidebar-label {
    color: #91B3A2;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.7px;
    margin: 20px 0 12px 5px;
    text-transform: uppercase;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 11px;
    border-radius: 9px;
    transition: 0.2s;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.10);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] p {
    color: #E1ECE5;
    font-size: 13px;
    font-weight: 500;
}

.sidebar-status {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 13px;
    padding: 16px;
    margin-top: 12px;
}

.sidebar-status-label {
    color: #B7D4C4;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 9px;
}

.sidebar-status-value {
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
}

.sidebar-status-detail {
    color: #A6C3B4;
    font-size: 11px;
    line-height: 1.8;
    margin-top: 6px;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #163C35 0%, #1B6551 65%, #23846A 100%);
    border-radius: 22px;
    padding: 43px 44px;
    margin-bottom: 32px;
    box-shadow: 0 12px 35px rgba(22,60,53,0.13);
}

.hero::after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    right: -65px;
    top: -110px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: 0 0 0 35px rgba(255,255,255,0.04),
                0 0 0 75px rgba(255,255,255,0.025);
}

.hero-label {
    display: inline-block;
    background: rgba(217,164,65,0.17);
    border: 1px solid rgba(240,203,121,0.35);
    border-radius: 30px;
    padding: 7px 13px;
    color: #F6DDA8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 19px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 36px;
    font-weight: 800 !important;
    line-height: 1.3;
    margin: 0 0 13px 0;
}

.hero p {
    color: #DCEBE3;
    font-size: 14px;
    line-height: 1.8;
    max-width: 680px;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin-top: 24px;
}

.hero-tag {
    color: #F3F8F4;
    font-size: 10px;
    font-weight: 600;
    padding: 8px 12px;
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 8px;
}

.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    color: #163C35;
    margin-top: 30px;
    margin-bottom: 5px;
}

.section-description {
    font-size: 12px;
    color: #849188;
    margin-bottom: 19px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E6ECE5;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 4px 15px rgba(31,60,45,0.035);
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: #9BCDB5;
    box-shadow: 0 10px 24px rgba(31,60,45,0.09);
}

.metric-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 15px;
}

.metric-label {
    font-size: 12px;
    font-weight: 600;
    color: #78877E;
}

.metric-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 33px;
    height: 33px;
    border-radius: 9px;
    background: #E7F3EC;
    color: #16866A;
    font-size: 17px;
}

.metric-value {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    color: #163C35;
}

.metric-caption {
    color: #9AA69E;
    font-size: 10px;
    margin-top: 5px;
}

.feature-card {
    background: #FFFFFF;
    border: 1px solid #E5EBE5;
    border-radius: 16px;
    padding: 23px;
    min-height: 166px;
    margin-bottom: 15px;
    box-shadow: 0 4px 14px rgba(31,60,45,0.035);
    transition: all 0.25s ease;
}

.feature-card:hover {
    transform: translateY(-4px);
    border-color: #9BCDB5;
}

.feature-icon {
    width: 40px;
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #E8F3EC;
    border-radius: 11px;
    font-size: 20px;
    margin-bottom: 15px;
}

.feature-card h3 {
    font-size: 15px;
    font-weight: 800;
    color: #163C35 !important;
}

.feature-card p {
    color: #849188;
    font-size: 12px;
    line-height: 1.7;
}

.workflow-card {
    background: #FFFFFF;
    border: 1px solid #E5EBE5;
    border-radius: 13px;
    padding: 19px;
    min-height: 126px;
}

.workflow-number {
    color: #16866A;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 10px;
}

.workflow-card h4 {
    font-size: 13px;
    color: #163C35 !important;
}

.workflow-card p {
    font-size: 11px;
    color: #87948C;
}

div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button,
div[data-testid="stDownloadButton"] button {
    background: linear-gradient(100deg, #16866A, #1D9B78) !important;
    color: #FFFFFF !important;
    border: 1px solid #16866A !important;
    border-radius: 9px !important;
    padding: 10px 19px !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    min-height: 42px;
    transition: all 0.2s ease;
}

div[data-testid="stButton"] button p,
div[data-testid="stFormSubmitButton"] button p,
div[data-testid="stDownloadButton"] button p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

div[data-testid="stButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:hover,
div[data-testid="stDownloadButton"] button:hover {
    background: #116B55 !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}

.stTextInput input,
.stNumberInput input {
    background: #FFFFFF;
    color: #24332E;
    border: 1px solid #DCE5DC;
    border-radius: 9px;
}

.stSelectbox div[data-baseweb="select"] {
    background: #FFFFFF;
    border-radius: 9px;
}

.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stFileUploader label {
    color: #45584E !important;
    font-weight: 600;
    font-size: 12px;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #A5CDB2;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E3EAE3;
    border-radius: 11px;
}

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EBE5;
    border-radius: 13px;
    padding: 17px;
}

div[data-testid="stMetricValue"] {
    color: #16866A;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer {
    border-top: 1px solid #E1E9E1;
    padding-top: 20px;
    margin-top: 45px;
    text-align: center;
    font-size: 10px;
    color: #98A59C;
    letter-spacing: 1px;
}

.small-text {
    color: #B7D0C2;
    font-size: 11px;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)


if "data" not in st.session_state:
    st.session_state.data = None

if "original_data" not in st.session_state:
    st.session_state.original_data = None

if "trained_model" not in st.session_state:
    st.session_state.trained_model = None

if "model_results" not in st.session_state:
    st.session_state.model_results = None


def show_header(title, description):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">✦ SMART DATA INTELLIGENCE PLATFORM</div>
        <h1>{title}</h1>
        <p>{description}</p>
        <div class="hero-tags">
            <span class="hero-tag">✦ Intelligent Analytics</span>
            <span class="hero-tag">◈ Data Insights</span>
            <span class="hero-tag">⌘ Machine Learning</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_section(title, description=""):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True
        )


def show_data_metrics(data):
    metrics = [
        ("Total Records", f"{data.shape[0]:,}", "▤", "Total dataset rows"),
        ("Total Features", f"{data.shape[1]:,}", "◈", "Dataset columns"),
        ("Missing Values", f"{int(data.isnull().sum().sum()):,}", "!", "Incomplete values"),
        ("Duplicate Rows", f"{int(data.duplicated().sum()):,}", "⧉", "Repeated records")
    ]

    columns = st.columns(4)

    for column, metric in zip(columns, metrics):
        with column:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-top">
                    <div class="metric-label">{metric[0]}</div>
                    <div class="metric-icon">{metric[2]}</div>
                </div>
                <div class="metric-value">{metric[1]}</div>
                <div class="metric-caption">{metric[3]}</div>
            </div>
            """, unsafe_allow_html=True)


def get_numeric_columns(data):
    return data.select_dtypes(include=np.number).columns.tolist()


def get_categorical_columns(data):
    categorical_columns = []

    for column in data.columns:
        dtype = data[column].dtype

        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            categorical_columns.append(column)

    return categorical_columns


def load_uploaded_data(uploaded_file):
    try:
        file_name = uploaded_file.name.lower()

        if file_name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)

        elif file_name.endswith((".xlsx", ".xls")):
            data = pd.read_excel(uploaded_file)

        else:
            st.error("Please upload a CSV or Excel file.")
            return

        if data.empty:
            st.error("The uploaded dataset is empty.")
            return

        st.session_state.data = data.copy()
        st.session_state.original_data = data.copy()
        st.session_state.trained_model = None
        st.session_state.model_results = None

        st.success("Dataset uploaded successfully!")

    except Exception as error:
        st.error(f"Unable to read the file: {error}")


def home_page():
    show_header(
        "Intelligence Starts With Data.",
        "An integrated AI-powered platform to clean, analyze, visualize and predict. "
        "Transform complex datasets into meaningful business insights."
    )

    show_section(
        "Platform Overview",
        "A quick snapshot of your analytics workspace."
    )

    if st.session_state.data is not None:
        show_data_metrics(st.session_state.data)

    else:
        metrics = [
            ("Workspace", "Ready", "✦", "Analytics workspace"),
            ("Data Analysis", "Available", "◈", "Statistical insights"),
            ("Visualization", "Available", "▥", "Interactive charts"),
            ("AI Prediction", "Available", "⌘", "Machine learning tools")
        ]

        columns = st.columns(4)

        for column, metric in zip(columns, metrics):
            with column:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-top">
                        <div class="metric-label">{metric[0]}</div>
                        <div class="metric-icon">{metric[2]}</div>
                    </div>
                    <div class="metric-value" style="font-size:21px;">
                        {metric[1]}
                    </div>
                    <div class="metric-caption">{metric[3]}</div>
                </div>
                """, unsafe_allow_html=True)

    show_section(
        "Explore The Platform",
        "Everything you need to transform raw data into actionable insights."
    )

    features = [
        ("📂", "Data Upload", "Import structured datasets in CSV and Excel formats."),
        ("🧹", "Data Cleaning", "Handle missing values, duplicates and inconsistent records."),
        ("📊", "Data Analysis", "Explore statistical summaries and discover data patterns."),
        ("📈", "Data Visualization", "Build interactive charts and understand relationships."),
        ("🤖", "Machine Learning", "Train prediction models and evaluate their performance."),
        ("🗄️", "Database Management", "Connect MySQL and store or retrieve datasets.")
    ]

    columns = st.columns(3)

    for index, feature in enumerate(features):
        with columns[index % 3]:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{feature[0]}</div>
                <h3>{feature[1]}</h3>
                <p>{feature[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    show_section(
        "How It Works",
        "A simple workflow from raw data to intelligent predictions."
    )

    workflow = [
        ("01", "Upload Data", "Import your CSV or Excel dataset."),
        ("02", "Clean Data", "Improve data quality and consistency."),
        ("03", "Analyze Data", "Discover trends and useful patterns."),
        ("04", "Predict Results", "Train models and generate predictions.")
    ]

    columns = st.columns(4)

    for column, item in zip(columns, workflow):
        with column:
            st.markdown(f"""
            <div class="workflow-card">
                <div class="workflow-number">STEP {item[0]}</div>
                <h4>{item[1]}</h4>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    if st.session_state.data is not None:
        show_section(
            "Current Dataset Preview",
            "A quick look at the dataset currently loaded in your workspace."
        )

        st.dataframe(
            st.session_state.data.head(5),
            width="stretch"
        )

    st.markdown("""
    <div class="footer">
        SMART DATA AI · INTELLIGENT ANALYTICS PLATFORM · BUILT WITH PYTHON & STREAMLIT
    </div>
    """, unsafe_allow_html=True)


def upload_page():
    show_header(
        "Data Upload",
        "Bring your data into the platform and start exploring your dataset."
    )

    show_section(
        "Import Your Dataset",
        "Upload a CSV or Excel file to get started."
    )

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, XLSX and XLS"
    )

    if uploaded_file is not None:
        load_uploaded_data(uploaded_file)

    if st.session_state.data is not None:
        data = st.session_state.data

        show_section(
            "Dataset Overview",
            "Review the structure and quality of your uploaded dataset."
        )

        show_data_metrics(data)

        st.markdown("### Dataset Preview")

        st.dataframe(
            data.head(10),
            width="stretch"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Column Names")
            st.write(data.columns.tolist())

        with col2:
            st.markdown("### Data Types")
            st.write(data.dtypes.astype(str))

        csv_data = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Current Dataset",
            data=csv_data,
            file_name="uploaded_dataset.csv",
            mime="text/csv"
        )


def cleaning_page():
    show_header(
        "Data Cleaning",
        "Improve dataset quality by identifying and resolving data inconsistencies."
    )

    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")
        return

    data = st.session_state.data.copy()

    show_section(
        "Data Quality Overview",
        "Understand missing values and duplicate records."
    )

    show_data_metrics(data)

    st.markdown("### Missing Value Report")

    missing_data = data.isnull().sum()

    missing_report = pd.DataFrame({
        "Column": missing_data.index,
        "Missing Values": missing_data.values,
        "Missing Percentage": (
            missing_data.values / len(data) * 100
        ).round(2)
    })

    st.dataframe(
        missing_report,
        width="stretch"
    )

    show_section(
        "Cleaning Operations",
        "Select an operation to improve your dataset."
    )

    operation = st.selectbox(
        "Choose a cleaning operation",
        [
            "Remove Duplicate Rows",
            "Handle Missing Values",
            "Remove Empty Columns",
            "Clean Column Names"
        ]
    )

    strategy = None

    if operation == "Handle Missing Values":
        strategy = st.selectbox(
            "Select Missing Value Strategy",
            [
                "Drop Rows",
                "Fill with Mean",
                "Fill with Median",
                "Fill with Mode",
                "Fill with Zero"
            ]
        )

    if st.button("Apply Cleaning Operation"):
        cleaner = DataCleaner(data)

        try:
            if operation == "Remove Duplicate Rows":
                data = cleaner.remove_duplicates()

            elif operation == "Handle Missing Values":
                strategy_map = {
                    "Drop Rows": "drop",
                    "Fill with Mean": "mean",
                    "Fill with Median": "median",
                    "Fill with Mode": "mode",
                    "Fill with Zero": "zero"
                }

                data = cleaner.handle_missing_values(
                    strategy_map[strategy]
                )

            elif operation == "Remove Empty Columns":
                data = cleaner.remove_empty_columns()

            elif operation == "Clean Column Names":
                data = cleaner.clean_column_names()

            st.session_state.data = data.copy()
            st.session_state.trained_model = None
            st.session_state.model_results = None

            st.success(
                "Data cleaning operation completed successfully!"
            )

        except Exception as error:
            st.error(f"Cleaning error: {error}")

    show_section(
        "Cleaned Dataset",
        "Preview and download your processed dataset."
    )

    st.dataframe(
        st.session_state.data.head(15),
        width="stretch"
    )

    cleaned_csv = st.session_state.data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Cleaned Dataset",
        data=cleaned_csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )


def analysis_page():
    show_header(
        "Data Analysis",
        "Explore your dataset through statistical summaries and data quality insights."
    )

    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")
        return

    data = st.session_state.data

    show_data_metrics(data)

    show_section(
        "Dataset Preview",
        "Explore the first records in your dataset."
    )

    st.dataframe(
        data.head(10),
        width="stretch"
    )

    show_section(
        "Statistical Summary",
        "Understand the distribution of numerical features."
    )

    numeric_data = data.select_dtypes(include=np.number)

    if not numeric_data.empty:
        st.dataframe(
            numeric_data.describe().T,
            width="stretch"
        )

    else:
        st.info("No numerical columns available for statistical analysis.")

    show_section(
        "Column Information",
        "Review data types, missing values and unique records."
    )

    column_info = pd.DataFrame({
        "Column Name": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Non-Null Values": data.notnull().sum().values,
        "Missing Values": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.dataframe(
        column_info,
        width="stretch"
    )

    show_section(
        "Correlation Analysis",
        "Identify relationships between numerical features."
    )

    if len(numeric_data.columns) >= 2:
        correlation = numeric_data.corr()

        figure = px.imshow(
            correlation,
            text_auto=True,
            color_continuous_scale=[
                "#F1F5E9",
                "#A8D5B5",
                "#16866A",
                "#163C35"
            ],
            title="Feature Correlation Matrix"
        )

        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#24332E")
        )

        st.plotly_chart(figure, width="stretch")

    else:
        st.info(
            "At least two numerical columns are required for correlation analysis."
        )


def visualization_page():
    show_header(
        "Data Visualization",
        "Transform your dataset into interactive and insightful visual reports."
    )

    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")
        return

    data = st.session_state.data

    numeric_columns = get_numeric_columns(data)
    categorical_columns = get_categorical_columns(data)

    show_section(
        "Visualization Studio",
        "Choose a chart type and configure the features you want to explore."
    )

    chart_type = st.selectbox(
        "Choose Visualization Type",
        [
            "Histogram",
            "Box Plot",
            "Scatter Plot",
            "Bar Chart",
            "Pie Chart",
            "Correlation Heatmap"
        ]
    )

    figure = None

    if chart_type == "Histogram":
        if numeric_columns:
            column = st.selectbox("Select Column", numeric_columns)

            figure = px.histogram(
                data,
                x=column,
                title=f"Distribution of {column}",
                color_discrete_sequence=["#16866A"]
            )
        else:
            st.warning("No numerical columns available.")

    elif chart_type == "Box Plot":
        if numeric_columns:
            column = st.selectbox("Select Column", numeric_columns)

            figure = px.box(
                data,
                y=column,
                title=f"Box Plot of {column}",
                color_discrete_sequence=["#D9A441"]
            )
        else:
            st.warning("No numerical columns available.")

    elif chart_type == "Scatter Plot":
        if len(numeric_columns) >= 2:
            col1, col2 = st.columns(2)

            with col1:
                x_column = st.selectbox("Select X-Axis", numeric_columns)

            with col2:
                y_options = [
                    column for column in numeric_columns
                    if column != x_column
                ]

                y_column = st.selectbox("Select Y-Axis", y_options)

            figure = px.scatter(
                data,
                x=x_column,
                y=y_column,
                title=f"{x_column} vs {y_column}",
                color_discrete_sequence=["#16866A"]
            )
        else:
            st.warning("At least two numerical columns are required.")

    elif chart_type == "Bar Chart":
        bar_columns = categorical_columns.copy()

        for column in numeric_columns:
            if data[column].nunique() <= 20:
                bar_columns.append(column)

        if bar_columns:
            column = st.selectbox("Select Category Column", bar_columns)

            counts = (
                data[column]
                .dropna()
                .astype(str)
                .value_counts()
                .head(20)
                .reset_index()
            )

            counts.columns = [column, "Count"]

            figure = px.bar(
                counts,
                x=column,
                y="Count",
                title=f"Category Distribution: {column}",
                color="Count",
                color_continuous_scale=[
                    "#E6F2EC",
                    "#8AC6A5",
                    "#16866A",
                    "#163C35"
                ]
            )
        else:
            st.warning("No suitable columns available for Bar Chart.")

    elif chart_type == "Pie Chart":
        pie_columns = categorical_columns.copy()

        for column in numeric_columns:
            if column not in pie_columns:
                pie_columns.append(column)

        if pie_columns:
            column = st.selectbox("Select Column for Pie Chart", pie_columns)

            pie_data = data[column].dropna()

            if pie_data.empty:
                st.warning("Selected column does not contain valid data.")

            else:
                if pd.api.types.is_numeric_dtype(pie_data):
                    if pie_data.nunique() > 15:
                        categories = pd.cut(
                            pie_data,
                            bins=5,
                            duplicates="drop"
                        ).astype(str)

                        counts = categories.value_counts().reset_index()

                    else:
                        counts = (
                            pie_data.astype(str)
                            .value_counts()
                            .reset_index()
                        )

                else:
                    counts = (
                        pie_data.astype(str)
                        .value_counts()
                        .head(10)
                        .reset_index()
                    )

                counts.columns = ["Category", "Count"]

                figure = px.pie(
                    counts,
                    names="Category",
                    values="Count",
                    title=f"Distribution of {column}",
                    hole=0.35,
                    color_discrete_sequence=[
                        "#163C35",
                        "#16866A",
                        "#83B99A",
                        "#D9A441",
                        "#B6D9C0",
                        "#A5CDB2",
                        "#E6F2EC",
                        "#5C9D82"
                    ]
                )

                figure.update_traces(
                    textposition="inside",
                    textinfo="percent+label"
                )
        else:
            st.warning("No suitable columns available for Pie Chart.")

    elif chart_type == "Correlation Heatmap":
        if len(numeric_columns) >= 2:
            correlation = data[numeric_columns].corr()

            figure = px.imshow(
                correlation,
                text_auto=True,
                color_continuous_scale=[
                    "#F1F5E9",
                    "#A8D5B5",
                    "#16866A",
                    "#163C35"
                ],
                title="Correlation Heatmap"
            )
        else:
            st.warning("At least two numerical columns are required.")

    if figure is not None:
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#24332E"),
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(figure, width="stretch")


def machine_learning_page():
    show_header(
        "Machine Learning",
        "Build intelligent prediction models and evaluate their performance."
    )

    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")
        return

    data = st.session_state.data

    if len(data.columns) < 2:
        st.warning("Your dataset must contain at least two columns.")
        return

    show_section(
        "Model Configuration",
        "Choose your target feature, problem type and machine learning algorithm."
    )

    target_column = st.selectbox(
        "Select Target Column",
        data.columns.tolist()
    )

    problem_type = st.selectbox(
        "Select Problem Type",
        ["Classification", "Regression"]
    )

    if problem_type == "Classification":
        algorithms = [
            "Random Forest",
            "Gradient Boosting",
            "Logistic Regression"
        ]
    else:
        algorithms = [
            "Random Forest",
            "Gradient Boosting",
            "Linear Regression"
        ]

    algorithm = st.selectbox(
        "Select Machine Learning Algorithm",
        algorithms
    )

    if st.button("Train Machine Learning Model"):
        try:
            with st.spinner("Training your model..."):
                model = MachineLearningModel()

                detected_type = model.detect_problem_type(
                    data[target_column].dropna()
                )

                expected_type = (
                    "classification"
                    if problem_type == "Classification"
                    else "regression"
                )

                if detected_type != expected_type:
                    raise ValueError(
                        f"The selected target appears to be {detected_type}. "
                        f"Please select the matching problem type."
                    )

                results = model.train_model(
                    data,
                    target_column,
                    algorithm
                )

                st.session_state.trained_model = model
                st.session_state.model_results = results

            st.success("Model training completed successfully!")

        except Exception as error:
            st.error(f"Model training failed: {error}")

    show_section(
        "Model Management",
        "Save your trained model or load a previously saved model."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Save Trained Model"):
            try:
                if st.session_state.trained_model is None:
                    st.warning("Please train a model before saving.")
                else:
                    os.makedirs("models", exist_ok=True)

                    st.session_state.trained_model.save_model(
                        "models/trained_model.pkl"
                    )

                    st.success("Model saved successfully!")

            except Exception as error:
                st.error(f"Unable to save model: {error}")

    with col2:
        if st.button("Load Saved Model"):
            try:
                model_path = "models/trained_model.pkl"

                if os.path.exists(model_path):
                    loaded_model = MachineLearningModel.load_model(
                        model_path
                    )

                    st.session_state.trained_model = loaded_model

                    st.success("Saved model loaded successfully!")

                else:
                    st.warning(
                        "No saved model found. Please train and save a model first."
                    )

            except Exception as error:
                st.error(f"Unable to load model: {error}")

    if st.session_state.model_results is not None:
        results = st.session_state.model_results

        show_section(
            "Model Performance",
            "Review the evaluation metrics of your trained model."
        )

        metric_columns = st.columns(max(1, len(results)))

        for column, (metric, value) in zip(
            metric_columns,
            results.items()
        ):
            with column:
                if isinstance(value, (int, float, np.number)):
                    st.metric(
                        metric.replace("_", " ").title(),
                        f"{value:.4f}"
                    )
                else:
                    st.metric(
                        metric.replace("_", " ").title(),
                        str(value)
                    )

    if st.session_state.trained_model is not None:
        show_section(
            "Generate Prediction",
            "Enter feature values to generate a prediction."
        )

        prediction_input = {}

        trained_features = (
            st.session_state.trained_model.feature_columns
        )

        for feature in trained_features:
            if feature not in data.columns:
                continue

            if pd.api.types.is_numeric_dtype(data[feature]):
                prediction_input[feature] = st.number_input(
                    f"Enter {feature}",
                    value=float(data[feature].median())
                    if data[feature].notna().any()
                    else 0.0
                )

            else:
                options = (
                    data[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if options:
                    prediction_input[feature] = st.selectbox(
                        f"Select {feature}",
                        options
                    )
                else:
                    prediction_input[feature] = st.text_input(
                        f"Enter {feature}"
                    )

        if st.button("Generate Prediction"):
            try:
                input_data = pd.DataFrame([prediction_input])

                prediction = (
                    st.session_state.trained_model.predict(input_data)
                )

                st.success(
                    f"Prediction Result: {prediction[0]}"
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


def database_page():
    show_header(
        "Database Management",
        "Connect your MySQL database and manage structured datasets securely."
    )

    show_section(
        "MySQL Connection",
        "Provide your database credentials to establish a connection."
    )

    with st.form("database_connection_form"):
        host = st.text_input("Host", value="localhost")

        port = st.number_input(
            "Port",
            value=3306,
            min_value=1,
            max_value=65535
        )

        username = st.text_input("Username", value="root")

        password = st.text_input("Password", type="password")

        database_name = st.text_input("Database Name")

        connect_button = st.form_submit_button("Connect to Database")

    if connect_button:
        try:
            connection = DatabaseConnection(
                host=host,
                user=username,
                password=password,
                database=database_name,
                port=int(port)
            )

            connection.connect()

            st.session_state.database_connection = connection

            st.success("Database connected successfully!")

        except Exception as error:
            st.error(f"Database connection failed: {error}")

    if "database_connection" in st.session_state:
        connection = st.session_state.database_connection

        show_section(
            "Database Operations",
            "Save your current dataset or retrieve existing database tables."
        )

        if st.session_state.data is not None:
            table_name = st.text_input(
                "Enter Table Name",
                value="uploaded_dataset"
            )

            if st.button("Save Current Dataset to MySQL"):
                try:
                    connection.save_dataframe(
                        st.session_state.data,
                        table_name
                    )

                    st.success("Dataset saved to MySQL successfully!")

                except Exception as error:
                    st.error(f"Unable to save dataset: {error}")

        if st.button("Show Database Tables"):
            try:
                tables = connection.get_tables()

                if tables:
                    st.write(tables)
                else:
                    st.info("No tables found in this database.")

            except Exception as error:
                st.error(f"Unable to retrieve tables: {error}")

        read_table = st.text_input("Enter Table Name to Read")

        if st.button("Read Table"):
            try:
                table_data = connection.read_dataframe(read_table)

                st.dataframe(
                    table_data,
                    width="stretch"
                )

            except Exception as error:
                st.error(f"Unable to read table: {error}")


with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon">✦</div>
        <div>
            <div class="brand-name">Smart Data AI</div>
            <div class="brand-subtitle">Analytics Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-label">Workspace Navigation</div>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Data Upload",
            "Data Cleaning",
            "Data Analysis",
            "Data Visualization",
            "Machine Learning",
            "Database Management"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-label">Dataset Status</div>',
        unsafe_allow_html=True
    )

    if st.session_state.data is not None:
        st.markdown(f"""
        <div class="sidebar-status">
            <div class="sidebar-status-label">● Dataset Loaded</div>
            <div class="sidebar-status-value">Ready to Analyze</div>
            <div class="sidebar-status-detail">
                {st.session_state.data.shape[0]:,} Records<br>
                {st.session_state.data.shape[1]:,} Features
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="sidebar-status">
            <div class="sidebar-status-label">○ Workspace Status</div>
            <div class="sidebar-status-value">Awaiting Dataset</div>
            <div class="sidebar-status-detail">
                Upload a CSV or Excel file to begin.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="small-text">
        <b>SMART DATA AI</b><br><br>
        AI-Powered Smart Data Analysis & Prediction System.<br><br>
        Built with Python, Streamlit and Machine Learning.
    </div>
    """, unsafe_allow_html=True)


if selected_page == "Home":
    home_page()

elif selected_page == "Data Upload":
    upload_page()

elif selected_page == "Data Cleaning":
    cleaning_page()

elif selected_page == "Data Analysis":
    analysis_page()

elif selected_page == "Data Visualization":
    visualization_page()

elif selected_page == "Machine Learning":
    machine_learning_page()

elif selected_page == "Database Management":
    database_page()