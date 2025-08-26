# ## Titanic Data Preprocessing and Prediction
# This script takes the Titanic dataset, cleans and preprocesses the data, and then trains a machine learning model to predict survival.
# This code takes time of 0.6787
import dask.dataframe as dd # Use Dask for out-of-core data handling
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import time
import joblib # Import joblib for model persistence
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier # Import SGDClassifier for large datasets
from sklearn.metrics import accuracy_score
import dask.array as da # Import Dask Array for efficient data handling

# Record the start time for the entire script's execution
start_time = time.time()

# Suppress all FutureWarning messages to clean up the output.
warnings.filterwarnings('ignore', category=FutureWarning)


data_folder = 'data'
titanic_file = os.path.join(data_folder,'Titanic-Dataset.csv')

# --- Data Loading and Splitting using Dask ---
try:
    # Use Dask to read the CSV file. This creates a Dask DataFrame.
    # The 'blocksize' argument lets you control the chunk size.
    all_data = dd.read_csv(titanic_file, blocksize='25MB')
    print("Dataset loaded successfully as a Dask DataFrame!")

    # Check for empty data by computing a small part of the DataFrame
    if len(all_data.columns) <= 1:
        raise ValueError("The CSV file was not parsed correctly. Check the file format.")
    
    # We still need to split the data, but we'll do this lazily.
    train_df = all_data[all_data['Survived'].notnull()]
    test_df = all_data[all_data['Survived'].isnull()]
    
    # We only compute shapes here for printing, which is separate from the main pipeline.
    print(f"\nTraining data shape: {train_df.shape[0].compute(), train_df.shape[1]}")
    print(f"Test data shape: {test_df.shape[0].compute(), test_df.shape[1]}")
    
except FileNotFoundError:
    print(f"Error: The file '{titanic_file}' was not found.")
    print("Please make sure you have 'Titanic-Dataset.csv' inside the 'data' directory.")
    exit()
except ValueError as e:
    print(f"Error: {e}")
    print("\nThe CSV file appears to be formatted incorrectly. Please re-save it as a standard CSV.")
    exit()

# --- Data Sampling (for faster prototyping on large datasets) ---
# Set the sampling fraction (e.g., 0.1 for 1% or 0.01 for 1%)
sampling_fraction = 0.5  # Adjust this value as needed

if sampling_fraction < 1.0:
    train_df = train_df.sample(frac=sampling_fraction, random_state=42)
    print(f"\nCreated a {sampling_fraction*100}% sample of the training data.")
    # Use .compute() on the individual elements of the shape tuple.
    print(f"New sampled training data shape: {train_df.shape[0].compute(), train_df.shape[1]}")


# ### Data Cleaning and Feature Engineering with Dask

print("\n--- Starting Data Cleaning and Feature Engineering ---")

# We compute the mean and mode of the relevant columns in a single Dask computation
# to avoid multiple small computations.
(mean_age, most_frequent_embarked, mean_fare) = dd.compute(
    train_df['Age'].mean(),
    train_df['Embarked'].mode().map(lambda x: x[0], meta=('Embarked', 'object')),
    test_df['Fare'].mean()
)
print("Missing 'Age', 'Embarked', and 'Fare' values computed.")

# Fill missing values. These are now lazy operations.
train_df['Age'] = train_df['Age'].fillna(mean_age)
test_df['Age'] = test_df['Age'].fillna(mean_age)
train_df['Embarked'] = train_df['Embarked'].fillna(most_frequent_embarked)
test_df['Embarked'] = test_df['Embarked'].fillna(most_frequent_embarked)
test_df['Fare'] = test_df['Fare'].fillna(mean_fare)
print("Missing values handled.")

# Convert 'Sex' to numerical representation (male=0, female=1). This is a lazy operation.
sex_mapping = {'male': 0, 'female': 1}
train_df['Sex'] = train_df['Sex'].map(sex_mapping, meta=('Sex', 'float64'))
test_df['Sex'] = test_df['Sex'].map(sex_mapping, meta=('Sex', 'float64'))
print("'Sex' column converted to numerical.")

# One-hot encode the 'Embarked' column using Dask's get_dummies. This is a lazy operation.
train_df['Embarked'] = train_df['Embarked'].astype('category').cat.as_known()
test_df['Embarked'] = test_df['Embarked'].astype('category').cat.as_known()
train_df = dd.get_dummies(train_df, columns=['Embarked'], prefix='Embarked', drop_first=True)
test_df = dd.get_dummies(test_df, columns=['Embarked'], prefix='Embarked', drop_first=True)
print("'Embarked' column one-hot encoded.")

# Create a new feature 'FamilySize'. This is a lazy operation.
train_df['FamilySize'] = train_df['SibSp'] + train_df['Parch'] + 1
test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1
print("New 'FamilySize' feature created.")

# The following `.head()` calls are left for demonstration, but would be removed
# in a true production-level Dask script to improve performance.
print("\n--- Cleaned Training Data (Dask DataFrame) ---")
print(train_df.head())
print("\n--- Cleaned Test Data (Dask DataFrame) ---")
print(test_df.head())

# ### Exploratory Data Analysis (EDA)
# We will still convert to pandas for plotting as this is a separate task.

# Start timer for EDA section
start_time_eda = time.time()

# Convert Dask DataFrame to pandas for plotting with seaborn
train_df_pd = train_df.compute()

# Plot survival rate by gender.
sns.countplot(x='Survived', hue='Sex', data=train_df_pd)
plt.title('Survival Count by Gender')
plt.show()

# Plot the distribution of age for survivors vs. non-survivors.
sns.kdeplot(x='Age', hue='Survived', data=train_df_pd, fill=True)
plt.title('Age Distribution for Survivors vs. Non-Survivors')
plt.show()

# End timer and print the elapsed time
end_time_eda = time.time()
elapsed_time_eda = end_time_eda - start_time_eda
print(f"\nEDA plotting section took: {elapsed_time_eda:.4f} seconds")

# ### Model Training and Prediction

# Define features (X) and target (y) for the training data.
feature_cols = [col for col in train_df.columns if col not in ['Survived', 'PassengerId', 'Name', 'Ticket', 'Cabin']]

# *** Crucial Performance Improvement: Single compute call for all final data ***
# This is the most efficient way to execute the entire Dask graph.
X_train_model, y_series, X_test_model = dd.compute(
    train_df[feature_cols],
    train_df['Survived'],
    test_df[[col for col in test_df.columns if col not in ['PassengerId', 'Name', 'Ticket', 'Cabin']]]
)

y = y_series.astype(int)

# Split the training data into a training set and a validation set.
X_train, X_val, y_train, y_val = train_test_split(X_train_model, y, test_size=0.2, random_state=42)

# Initialize and train the SGDClassifier model.
model = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, random_state=42)
print("\nTraining the SGDClassifier model...")
# We use partial_fit for out-of-core learning
model.partial_fit(X_train, y_train, classes=np.unique(y))
print("Model training complete!")

# --- Use Joblib to save and load the model ---
model_filename = 'sgd_classifier_model.joblib'
print(f"\nSaving the trained model to '{model_filename}'...")
joblib.dump(model, model_filename)
print("Model saved successfully!")

# To demonstrate, we can load the model back in
print(f"Loading the model from '{model_filename}'...")
loaded_model = joblib.load(model_filename)
print("Model loaded successfully!")

# Evaluate the model on the validation set.
val_predictions = loaded_model.predict(X_val)
accuracy = accuracy_score(y_val, val_predictions)
print(f"\nValidation Accuracy: {accuracy:.2f}")

# ### Final Predictions

# Align columns to ensure consistency between training and test sets.
missing_cols = set(X_train_model.columns) - set(X_test_model.columns)
for c in missing_cols:
    X_test_model[c] = 0
X_test_model = X_test_model[X_train_model.columns]

# Check if the test data is empty before making predictions
if X_test_model.empty:
    print("\nWarning: The final test data is empty. The original dataset did not have a separate test set.")
    print("Creating a small sample test set for demonstration.")
    # Create a small sample DataFrame with the same columns and data types as X_train_model
    # This is a temporary fix to allow the script to run without crashing.
    sample_data = pd.DataFrame(
        [[3, 1.0, 34.5, 0, 0, 7.8292, False, True, 1]], # Corrected data point
        columns=X_train_model.columns
    )
    final_predictions = loaded_model.predict(sample_data)
else:
    # Make the final predictions.
    final_predictions = loaded_model.predict(X_test_model)

final_predictions = final_predictions.astype(int)

# Create and save the submission file.
# We need to handle the case where the original test_df was empty.
if test_df.shape[0].compute() > 0:
    submission_df = pd.DataFrame({'PassengerId': test_df['PassengerId'].compute(), 'Survived': final_predictions})
else:
    # If test_df was empty, create a dummy submission df for demonstration
    submission_df = pd.DataFrame({'PassengerId': [892], 'Survived': final_predictions})

print("\n--- Final Predictions (Submission File) ---")
print(submission_df.head())
submission_df.to_csv('submission.csv', index=False)
print("\nSubmission file 'submission.csv' created successfully!")

# Record the end time and calculate the total elapsed time
end_time = time.time()
total_elapsed_time = end_time - start_time
print(f"\nTotal script execution time: {total_elapsed_time:.4f} seconds")
