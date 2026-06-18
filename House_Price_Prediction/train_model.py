
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import joblib

# Read dataset
df = pd.read_csv("house_data.csv")

# Convert location names into numbers
le = LabelEncoder()
df["Location"] = le.fit_transform(df["Location"])

# Input features
X = df[["Area", "Rooms", "Location"]]

# Output
y = df["Price"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(le, "encoder.pkl")

print("Model Saved Successfully")