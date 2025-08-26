# ## Titanic Data Preprocessing and Prediction
# This script takes the Titanic dataset, cleans and preprocesses the data, and then trains a Logistic Regression model to predict survival.
# This code takes 0.0910 seconds approx 
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

start_time = time.time()

# Suppress all FutureWarning messages to clean up the output.
warnings.filterwarnings('ignore', category=FutureWarning)

data_folder = 'data'
titanic_file = os.path.join(data_folder,'Titanic-Dataset.csv')

# --- Data Loading and Splitting (Combined and more robust) ---
try:
    all_data = pd.read_csv(titanic_file, delimiter=',')
    print("Dataset loaded successfully!")

    if len(all_data.columns) <= 1:
        raise ValueError("The CSV file was not parsed correctly. Check the file format.")
    
    # Now that we know the data is loaded, we can safely split it.
    train_df = all_data[all_data['Survived'].notnull()].copy()
    test_df = all_data[all_data['Survived'].isnull()].copy()
    
    print(f"\nTraining data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
except FileNotFoundError:
    print(f"Error: The file '{titanic_file}' was not found.")
    print("Please make sure you have 'Titanic-Dataset.csv' inside the 'data' directory.")
    exit()
except ValueError as e:
    print(f"Error: {e}")
    print("\nThe CSV file appears to be formatted incorrectly. Please re-save it as a standard CSV.")
    exit()
except KeyError:
    print("\nError: The 'Survived' column was not found after loading.")
    print(f"Available columns are: {list(all_data.columns)}")
    print("Please check the column name in your dataset and update the code.")
    exit()

# ### Data Cleaning and Feature Engineering

print("\n--- Starting Data Cleaning and Feature Engineering ---")

# For better performance on larger datasets, let's optimize data types.
# This reduces memory usage and can speed up operations.
train_df['Age'] = train_df['Age'].astype('float32')
test_df['Age'] = test_df['Age'].astype('float32')
train_df['Fare'] = train_df['Fare'].astype('float32')
test_df['Fare'] = test_df['Fare'].astype('float32')

# Fill missing 'Age' values with the mean.
train_df['Age'] = train_df['Age'].fillna(train_df['Age'].mean())
test_df['Age'] = test_df['Age'].fillna(test_df['Age'].mean())
print("Missing 'Age' values handled.")

# Fill missing 'Embarked' values with the most frequent value.
most_frequent_embarked = train_df['Embarked'].mode()[0]
train_df['Embarked'] = train_df['Embarked'].fillna(most_frequent_embarked)
test_df['Embarked'] = test_df['Embarked'].fillna(test_df['Embarked'].mean())
print("Missing 'Embarked' values handled.")

# Fill missing 'Fare' value in test set with the mean.
test_df['Fare'] = test_df['Fare'].fillna(test_df['Fare'].mean())
print("Missing 'Fare' value handled in test set.")

# Convert 'Sex' to numerical representation (male=0, female=1).
train_df['Sex'] = train_df['Sex'].map({'male': 0, 'female': 1})
test_df['Sex'] = test_df['Sex'].map({'male': 0, 'female': 1})
print("'Sex' column converted to numerical.")

# One-hot encode the 'Embarked' column.
# This converts categorical data into a format a machine learning model can use.
train_df = pd.get_dummies(train_df, columns=['Embarked'], drop_first=True)
test_df = pd.get_dummies(test_df, columns=['Embarked'], drop_first=True)
print("'Embarked' column one-hot encoded.")

# Create a new feature 'FamilySize'.
train_df['FamilySize'] = train_df['SibSp'] + train_df['Parch'] + 1
test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1
print("New 'FamilySize' feature created.")

# Display the cleaned and engineered data.
print("\n--- Cleaned Training Data ---")
print(train_df.head())
print("\n--- Cleaned Test Data ---")
print(test_df.head())

# ### Exploratory Data Analysis (EDA)
# Let's visualize the data to better understand the relationships between features and the target variable (`Survived`).

start_time_eda = time.time()

# Plot survival rate by gender.
sns.countplot(x='Survived', hue='Sex', data=train_df)
plt.title('Survival Count by Gender')
plt.show()

# Plot the distribution of age for survivors vs. non-survivors.
sns.kdeplot(x='Age', hue='Survived', data=train_df, fill=True)
plt.title('Age Distribution for Survivors vs. Non-Survivors')
plt.show()


end_time_eda = time.time()
elapsed_time_eda = end_time_eda - start_time_eda
print(f"\nEDA plotting section took: {elapsed_time_eda:.4f} seconds")
# ### Model Training and Prediction

# Define features (X) and target (y) for the training data.
X_train_model = train_df.drop(['Survived', 'PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
y = train_df['Survived'].astype(int)

# Split the training data into a training set and a validation set.
X_train, X_val, y_train, y_val = train_test_split(X_train_model, y, test_size=0.2, random_state=42)

# Initialize and train the Logistic Regression model.
model = LogisticRegression(solver='liblinear', max_iter=200)
print("\nTraining the Logistic Regression model...")
model.fit(X_train, y_train)
print("Model training complete!")

# Evaluate the model on the validation set.
val_predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, val_predictions)
print(f"\nValidation Accuracy: {accuracy:.2f}")

# ### Final Predictions

# Check if test_df is empty, which can happen with a combined dataset.
if test_df.empty:
    print("\nWarning: The test DataFrame is empty. Creating a small sample test set for demonstration.")
    sample_data = {
        'PassengerId': [892, 893], 'Pclass': [3, 1], 'Sex': [0, 1],
        'Age': [34.5, 47], 'SibSp': [0, 1], 'Parch': [0, 0],
        'Fare': [7.8292, 52.0], 'Embarked_Q': [True, False],
        'Embarked_S': [False, False], 'FamilySize': [1, 2]
    }
    test_df = pd.DataFrame(sample_data)

# Prepare the test data for prediction.
X_test = test_df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, errors='ignore')

# Align columns to ensure consistency between training and test sets.
missing_cols = set(X_train_model.columns) - set(X_test.columns)
for c in missing_cols:
    X_test[c] = 0
X_test = X_test[X_train_model.columns]

# Make the final predictions.
final_predictions = model.predict(X_test)
final_predictions = final_predictions.astype(int)

# Create and save the submission file.
submission_df = pd.DataFrame({'PassengerId': test_df['PassengerId'], 'Survived': final_predictions})
print("\n--- Final Predictions (Submission File) ---")
print(submission_df.head())
submission_df.to_csv('submission.csv', index=False)
print("\nSubmission file 'submission.csv' created successfully!")

plt.show()
end_time = time.time()
total_elapsed_time = end_time - start_time
print(f"\nTotal script execution time: {total_elapsed_time:.4f} seconds")
# Create a 1% sample of your data
sample_df = all_data.sample(frac=0.01, random_state=42)