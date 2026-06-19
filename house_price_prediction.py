from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
housing = fetch_california_housing()

X = housing.data
y = housing.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Accuracy score
score = r2_score(y_test, predictions)

print("R2 Score:", round(score, 2))

# Example prediction
sample = [X_test[0]]
predicted_price = model.predict(sample)

print("Predicted House Price:", round(predicted_price[0], 2))