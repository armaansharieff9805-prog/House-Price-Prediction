import pandas as pd
from sklearn.linear_model import LinearRegression

# House data
data = {
    'Area': [1000, 1200, 1500, 1800, 2000],
    'Rooms': [2, 2, 3, 3, 4],
    'Price': [30, 35, 50, 65, 80]
}

# Create table
df = pd.DataFrame(data)

# Input and output
X = df[['Area', 'Rooms']]
y = df['Price']

# Train model
model = LinearRegression()
model.fit(X, y)

# User input
area = int(input("Enter Area: "))
rooms = int(input("Enter Rooms: "))

# Predict
price = model.predict([[area, rooms]])

# Show result
print("Predicted House Price:", round(price[0], 2), "Lakhs")