Titanic Survival Prediction Project

This repository contains a series of Python scripts and a Jupyter Notebook for the classic Titanic survival prediction task. The project demonstrates data loading, cleaning, feature engineering, and model training using various libraries, including pandas, sklearn, and Dask for scalable data processing.
Files in this Repository

    app.py: The initial Python script using pandas and LogisticRegression to build and evaluate a survival prediction model.

    app01.py: An updated version of the script that incorporates Dask for out-of-core data handling and uses an SGDClassifier for efficient training on potentially large datasets. This version also includes model persistence using joblib.

    main.ipynb: A Jupyter Notebook that provides a step-by-step walkthrough of the data preprocessing, exploratory data analysis (EDA), and model training process. This is ideal for interactive exploration.

    main01.py: A final, optimized Python script that combines the Dask pipeline with the SGDClassifier and includes robust error handling and a final prediction pipeline. This is the recommended script for running the complete process.

    data/: This directory should contain the Titanic-Dataset.csv file required for all scripts to run.

Key Features

    Data Cleaning and Preprocessing: Handles missing values, converts categorical variables (Sex, Embarked) to a numerical format, and creates a new FamilySize feature.

    Model Training: Uses both LogisticRegression (in app.py and main.ipynb) and SGDClassifier (in app01.py and main01.py) to predict survival. The SGDClassifier is particularly useful for large-scale data.

    Scalable Data Handling: app01.py and main01.py leverage the Dask library to efficiently process datasets that are too large to fit into memory.

    Exploratory Data Analysis (EDA): The main.ipynb notebook includes visualizations to help understand the data and the relationships between different features and survival.

    Model Persistence: The trained model is saved to a file (sgd_classifier_model.joblib) and can be reloaded for making predictions without retraining.

How to Run the Scripts
Prerequisites

Make sure you have the necessary Python libraries installed. You can install them using pip:

pip install pandas numpy scikit-learn seaborn matplotlib dask joblib

You also need to place the Titanic-Dataset.csv file in a data directory inside your project folder.
Running the main01.py script

For the most robust and optimized experience, run the main01.py script from your terminal:

python main01.py

This will execute the entire pipeline, from data loading to creating a submission.csv file with your final predictions.
