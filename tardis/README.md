## Project Name : 

Tardis

## Description :

The TARDIS project is a mission carried out for the SNCF data analysis service. The objective is to analyze historical train delay data, identify recurring patterns, and develop a Machine Learning model capable of predicting future delays.

The project results in the creation of an interactive Streamlit dashboard, allowing users to visualize traffic statistics and estimate the potential delay of their journey.

## Installation : 

--1-- 

git clone git@github.com:EpitechBachelorPromo2028/B-DAT-200-STG-2-1-tardis-6.git

cd tardis

--2--

python/python3 -m venv venv

source venv/bin/activate

--3--

pip install -r requirements.txt

## Usage :

1. Data Preparation: Run tardis_eda.ipynb to clean the raw data, perform exploratory analysis, and generate the cleaned_dataset.csv file.

2. Model Training: Execute tardis_model.ipynb to train your machine learning model and save it (e.g., as model.pkl or model.joblib).

3. Dashboard: Launch the interactive web app by running streamlit run tardis_dashboard.py in your terminal to view insights and make predictions.

## Authors :

YTG - Data Analysis, Modeling & Dashboard Development

This project was created as part of the EPITECH curriculum