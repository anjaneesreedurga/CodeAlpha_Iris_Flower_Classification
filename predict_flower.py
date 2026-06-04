import joblib

# Load model
model = joblib.load("iris_model.pkl")

print("Enter Flower Measurements")

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width: "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width: "))

prediction = model.predict([
    [sepal_length,
     sepal_width,
     petal_length,
     petal_width]
])

print("\nPredicted Species:", prediction[0])