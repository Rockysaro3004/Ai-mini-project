# House Price Prediction with Naive Bayes
# Example Usage

import pandas as pd
import numpy as np
from house_price_prediction import HousePricePredictor, create_sample_dataset

# Create sample dataset
df = create_sample_dataset()
print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Initialize predictor
predictor = HousePricePredictor()

# Prepare data
X, y = predictor.prepare_data(df)  # 'price' is the default target column

# Split the data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
predictor.train(X_train, y_train)

# Make predictions
y_pred = predictor.predict(X_test)

# Evaluate
from sklearn.metrics import accuracy_score, classification_report
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

class_names = ['high', 'low', 'medium']
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# Example: Predict price category for a new house
new_house = pd.DataFrame({
    'bedrooms': [4],
    'bathrooms': [3],
    'size_sqft': [2500],
    'location': ['urban'],
    'age': [5],
    'garage': [2]
})

# Preprocess the new house data (similar to training data)
for column, encoder in predictor.label_encoders.items():
    if column in new_house.columns:
        new_house[column] = encoder.transform(new_house[column].astype(str))
        
# Ensure the same column order as training
new_house = new_house[predictor.feature_columns]

# Predict
prediction = predictor.predict(new_house)
prediction_proba = predictor.predict_proba(new_house)

class_names = ['high', 'low', 'medium']
predicted_category = class_names[prediction[0]]

print(f"\nNew house features: {new_house.iloc[0].to_dict()}")
print(f"Predicted price category: {predicted_category}")
print(f"Prediction probabilities: {dict(zip(class_names, prediction_proba[0]))}")