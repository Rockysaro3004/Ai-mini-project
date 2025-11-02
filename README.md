# House Price Prediction with Naive Bayes Classifier

This project implements a house price prediction model using a Naive Bayes classifier. The model takes various features of a house (number of bedrooms, bathrooms, size, location, etc.) and predicts the price category (low, medium, high).

## Features

- Implements Gaussian Naive Bayes classifier for house price prediction
- Handles categorical and numerical features
- Provides model evaluation metrics
- Includes visualization of feature correlations
- Example prediction functionality

## Requirements

- Python 3.6+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Installation

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

Run the prediction model:

```bash
python house_price_prediction.py
```

This will:
1. Create a sample dataset of houses
2. Train a Naive Bayes model on the data
3. Evaluate the model's performance
4. Show an example prediction
5. Display visualizations of the results

## Custom Data

To use your own dataset:

1. Load your data into a pandas DataFrame
2. Ensure the DataFrame has a 'price' column for the target variable
3. Pass your DataFrame to the predictor's methods

## Model Details

The model uses a Gaussian Naive Bayes classifier, which assumes that features follow a normal distribution. Prices are converted to categories (low, medium, high) using quantiles for classification.

Note: Naive Bayes is not typically the best choice for regression problems like price prediction, but this implementation demonstrates using it for educational purposes by converting the problem to a classification task.