# === Task 5: Linear Regression ===
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("StudentsPerformance.csv")
df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

X = df[["reading_score"]].values
y = df["writing_score"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(X_train, y_train)
y_pred = lr.predict(X_test)

r2 = r2_score(y_test, y_pred)
print("R²:", round(r2,3))
print("Slope:", lr.coef_[0], "Intercept:", lr.intercept_)

plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color="red", label="Predicted")
plt.xlabel("Reading Score"); plt.ylabel("Writing Score")
plt.title("Linear Regression: Writing vs Reading")
plt.legend(); plt.show()

# Interpretation
if r2 >= 0.7:
    print("→ Strong linear relationship.")
elif r2 >= 0.4:
    print("→ Moderate relationship.")
else:
    print("→ Weak or negligible relationship.")
