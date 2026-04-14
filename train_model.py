import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/heart.csv"

def train():
    print("Loading data...")
    try:
        heart_data = pd.read_csv("heart.csv")
    except FileNotFoundError:
        print("heart.csv not found locally. Downloading...")
        heart_data = pd.read_csv(url)
        heart_data.to_csv("heart.csv", index=False)
        print("Downloaded and saved heart.csv")

    print(heart_data.head())
    
    # Check if 'target' is in columns, else we might have the wrong dataset
    if 'target' not in heart_data.columns:
        print("Error: The downloaded dataset does not have a 'target' column. Please check the dataset source.")
        return

    # Prepare features and target
    X = heart_data.drop(columns='target', axis=1)
    Y = heart_data['target']

    # Train-test split
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

    # Initialize and train model
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000) # Added max_iter to prevent convergence warning
    model.fit(X_train, Y_train)

    # Accuracy checks
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    print('Accuracy on training data:', accuracy_score(train_pred, Y_train))
    print('Accuracy on testing data:', accuracy_score(test_pred, Y_test))

    # Save ONLY the logistic regression model
    joblib.dump(model, "logistic_regression_model.pkl")
    print("Model saved to logistic_regression_model.pkl")

    # Save feature names too if needed for app
    joblib.dump(list(X.columns), "feature_names.pkl")

if __name__ == "__main__":
    train()
