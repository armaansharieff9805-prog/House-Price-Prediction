
import joblib

# Load model and encoder
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

# User input
area = float(input("Enter Area: "))
rooms = int(input("Enter Rooms: "))
location = input("Enter Location (Chennai/Bangalore/Hyderabad/Mumbai): ")

# Convert location to number
loc = encoder.transform([location])[0]

# Predict price
price = model.predict([[area, rooms, loc]])

# Display result
print("Estimated House Price:", round(price[0]))