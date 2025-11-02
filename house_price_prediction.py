import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class HousePricePredictor:
    def __init__(self):
        self.model = GaussianNB()
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_trained = False
        
    def prepare_data(self, df, target_column='price'):
        """
        Prepare data for training by encoding categorical variables and scaling features
        """
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Store feature column names
        self.feature_columns = X.columns.tolist()
        
        # Encode categorical variables
        for column in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[column] = le.fit_transform(X[column].astype(str))
            self.label_encoders[column] = le
            
        # Convert target to categorical for Naive Bayes
        # We'll categorize prices into low, medium, high
        y_quantiles = pd.qcut(y, q=3, labels=['low', 'medium', 'high'])
        y = LabelEncoder().fit_transform(y_quantiles)
        
        return X, y
    
    def train(self, X, y):
        """
        Train the Naive Bayes model
        """
        # Scale the features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train the model
        self.model.fit(X_scaled, y)
        self.is_trained = True
    
    def predict(self, X):
        """
        Make predictions using the trained model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale the features
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale the features
        X_scaled = self.scaler.transform(X)
        
        # Get prediction probabilities
        return self.model.predict_proba(X_scaled)

def create_sample_dataset():
    """
    Create a sample house price dataset for demonstration
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    size_sqft = np.random.normal(2000, 500, n_samples)
    size_sqft = np.clip(size_sqft, 500, 5000)
    location = np.random.choice(['urban', 'suburban', 'rural'], n_samples)
    age = np.random.randint(0, 50, n_samples)
    garage = np.random.choice([0, 1, 2], n_samples)
    
    # Create price based on features (with some noise)
    price = (
        bedrooms * 20000 +
        bathrooms * 15000 +
        size_sqft * 100 +
        (location == 'urban') * 50000 +
        (location == 'suburban') * 20000 +
        -age * 1000 +
        garage * 10000 +
        np.random.normal(0, 20000, n_samples)
    )
    price = np.clip(price, 50000, 1000000)  # Ensure reasonable price range
    
    # Create DataFrame
    df = pd.DataFrame({
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'size_sqft': size_sqft,
        'location': location,
        'age': age,
        'garage': garage,
        'price': price
    })
    
    return df

def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """
    Evaluate model performance
    """
    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Classification report
    class_names = ['high', 'low', 'medium']
    report = classification_report(y_true, y_pred, target_names=class_names)
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    
    return accuracy

def main():
    print("House Price Prediction with Naive Bayes Classifier")
    print("=" * 50)
    
    # Create or load dataset
    print("Creating sample dataset...")
    df = create_sample_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Dataset columns: {list(df.columns)}")
    
    # Display basic statistics
    print("\nDataset Info:")
    print(df.describe())
    
    # Initialize predictor
    predictor = HousePricePredictor()
    
    # Prepare data
    print("\nPreparing data...")
    X, y = predictor.prepare_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    print("Training the model...")
    predictor.train(X_train, y_train)
    
    # Make predictions
    print("Making predictions...")
    y_pred = predictor.predict(X_test)
    y_pred_proba = predictor.predict_proba(X_test)
    
    # Evaluate model
    print("\nModel Evaluation:")
    accuracy = evaluate_model(y_test, y_pred, y_pred_proba)
    
    # Feature importance (using standard deviation of likelihoods)
    print("\nModel Parameters (feature statistics):")
    print("Number of features:", predictor.model.theta_.shape[1])
    
    # Example prediction
    print("\nExample Prediction:")
    sample_house = pd.DataFrame({
        'bedrooms': [3],
        'bathrooms': [2],
        'size_sqft': [1800],
        'location': ['suburban'],
        'age': [10],
        'garage': [1]
    })
    
    # Encode categorical variables in the sample
    for column, encoder in predictor.label_encoders.items():
        if column in sample_house.columns:
            sample_house[column] = encoder.transform(sample_house[column].astype(str))
    
    # Ensure column order matches training data
    sample_house = sample_house[predictor.feature_columns]
    
    prediction = predictor.predict(sample_house)
    prediction_proba = predictor.predict_proba(sample_house)
    
    # Convert prediction back to category name
    class_names = ['high', 'low', 'medium']
    predicted_category = class_names[prediction[0]]
    
    print(f"Sample house features: {sample_house.iloc[0].to_dict()}")
    print(f"Predicted price category: {predicted_category}")
    print(f"Prediction probabilities: {dict(zip(class_names, prediction_proba[0]))}")
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    # Plot 1: Actual vs Predicted
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted Categories')
    
    # Plot 2: Feature correlations
    plt.subplot(1, 2, 2)
    # Create a copy of the original df for correlation calculation
    df_numeric = df.copy()
    for column in df_numeric.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_numeric[column] = le.fit_transform(df_numeric[column].astype(str))
    correlation_matrix = df_numeric.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlations')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()