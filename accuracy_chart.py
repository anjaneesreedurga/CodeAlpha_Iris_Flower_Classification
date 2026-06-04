import matplotlib.pyplot as plt

models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "SVM"
]

accuracy = [100, 100, 100, 100, 100]

plt.figure(figsize=(10,5))

plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

plt.ylim(95, 101)

plt.savefig("screenshots/accuracy_comparison.png")

plt.show()