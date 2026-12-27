# AI-Powered Smart Data Analysis & Prediction System

## Project Overview

AI-Powered Smart Data Analysis & Prediction System is a Python-based web application designed to simplify data processing, analysis, visualization, and machine learning predictions.

The platform provides an interactive dashboard where users can upload datasets, clean data, generate visualizations, train machine learning models, make predictions, and manage datasets using MySQL.

## Key Features

- **Data Upload:** Upload CSV and Excel datasets.
- **Data Cleaning:** Handle missing values, duplicate records, and empty columns.
- **Data Analysis:** Generate statistical summaries and correlation analysis.
- **Data Visualization:** Create interactive charts and graphs.
- **Machine Learning:** Train classification and regression models.
- **Prediction:** Generate predictions using trained models.
- **Model Management:** Save and load trained machine learning models.
- **Database Management:** Connect to MySQL and save or retrieve datasets.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Database | MySQL |
| Database Connectivity | SQLAlchemy, PyMySQL |
| Model Storage | Joblib |

## Machine Learning Algorithms

### Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Linear Regression

### Classification
- Random Forest Classifier
- Gradient Boosting Classifier
- Logistic Regression

## Project Structure

```text
Smart_Data_Analysis_AI/
│
├── app.py
├── requirements.txt
│
├── data/
│
├── database/
│   ├── __init__.py
│   └── db_connection.py
│
├── models/
│   └── trained_model.pkl
│
└── modules/
    ├── __init__.py
    ├── data_cleaning.py
    ├── data_visualization.py
    └── machine_learning.py
```

## Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project Folder

```bash
cd Smart_Data_Analysis_AI
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

## Database Configuration

The application supports MySQL database connectivity.

Provide the following details in the Database Management section:

- Host
- Port
- Username
- Password
- Database Name

## Project Workflow

1. Upload a dataset.
2. Clean the dataset.
3. Analyze the data.
4. Generate visualizations.
5. Select a target column.
6. Train a machine learning model.
7. Evaluate model performance.
8. Generate predictions.
9. Save or load trained models.
10. Store or retrieve datasets using MySQL.

## Future Enhancements

- Advanced model evaluation.
- Automated feature selection.
- More machine learning algorithms.
- User authentication.
- Cloud deployment.
- Automated report generation.

## Author

Developed as a Python-based AI and Data Analytics project.