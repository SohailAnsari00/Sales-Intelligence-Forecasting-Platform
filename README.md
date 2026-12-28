# Sales-Intelligence-Forecasting-Platform

## 📌 Project Overview
This project is an end-to-end **sales analytics and forecasting platform** designed to transform raw retail transaction data into meaningful business insights and future sales predictions.

The goal of this project is to simulate a **real-world enterprise data workflow**, covering:
- Data ingestion and cleaning
- Structured storage using SQL
- Analytical insights
- Machine learning–based forecasting
- Interactive business dashboards

The project is built incrementally, following **industry best practices** used in large organizations.

---

## 🎯 Objectives
- Build a reproducible data cleaning and ETL pipeline
- Store and analyze structured sales data using MySQL
- Perform SQL-based business analysis
- Analyze customer purchasing behavior using RFM analysis
- Segment customers using KMeans clustering
- Forecast future sales using machine learning
- Build interactive Power BI dashboards for business insights

---

## 🧰 Tech Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn, Power BI
- **Database:** MySQL
- **Database Connectivity:** SQLAlchemy, PyMySQL
- **Machine Learning:** Scikit-learn, XGBoost
- **Customer Analytics:** RFM Analysis, KMeans Clustering
- **Forecasting Models:** Linear Regression, Random Forest, XGBoost, Seasonal Naive
- **Model Evaluation:** MAE, RMSE, Time-Series Cross-Validation, Rolling-Origin Backtesting
- **ETL:** Data Ingestion, Data Cleaning, Feature Engineering, Data Transformation

---

## 📊 Dataset
**Online Retail Dataset (Kaggle)**

The dataset contains transactional records from an online retail business, including: 

- Invoice number
- Product description
- Quantity
- Unit price
- Invoice date
- Customer ID
- Country

The original Kaggle dataset contains approximately **542,000 transaction records**. The data undergoes cleaning, validation, transformation, and feature engineering before being loaded into MySQL for analysis and forecasting.

---

## 🔄 Project Workflow

```text
Kaggle CSV Dataset
        ↓
Python / Pandas
        ↓
Data Cleaning & Feature Engineering
        ↓
MySQL Database
        ↓
SQL Analytics
        ↓
RFM Analysis + KMeans
        ↓
Sales Forecasting
        ↓
Power BI Dashboard
``` 

---

## 🚧 Project Status

- ✅ Kaggle dataset integrated
- ✅ Data ingestion pipeline
- ✅ Data cleaning and transformation
- ✅ Feature engineering
- ✅ MySQL integration
- ✅ SQL analytics
- ✅ RFM analysis and KMeans clustering
- ✅ Machine learning-based sales forecasting
- ✅ Model comparison and backtesting
- 🔄 Power BI dashboard (In Progress)

This README will be updated as the project progresses.

---

## 💡 Motivation
This project was built to demonstrate **end-to-end ownership of data**, from raw ingestion to business decision-making, following practices commonly used in enterprise analytics teams.

---

## 📬 Future Enhancements
- Improve forecasting model evaluation
- Compare multiple forecasting approaches
- Add additional business KPIs
- Improve customer segmentation
- Automate the ETL pipeline
---

## 📂 Project Structure

```text
Sales-Intelligence-Forecasting-Platform/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── (20 generated CSV files)
│
├── etl/
│   ├── ingest_data.py
│   ├── clean_transform.py
│   └── load_to_mysql.py
│
├── analysis/
│   ├── rfm_analysis.py
│   └── sales_forecasting_renew.py
│
├── sql/
│   └── queries.sql
│
├── powerbi/
│   ├── powerbi_export.py
│   └── screenshots/
│
├── requirements.txt
├── .gitignore
└── README.md
```