# === Task 3: SVM Classification ===
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

df = pd.read_csv("StudentsPerformance.csv")
df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

# 3a) Define Result
df["avg_score"] = df[["math_score","reading_score","writing_score"]].mean(axis=1)
df["Result"] = np.where(df["avg_score"] >= 50, "Pass", "Fail")

# 3b) Split data
X = df[["math_score","reading_score","writing_score"]]
y = (df["Result"] == "Pass").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3c) Train SVM model
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))
model.fit(X_train, y_train)

# 3d) Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", round(acc,4))
print("\n", classification_report(y_test, y_pred, target_names=["Fail","Pass"]))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail","Pass"], yticklabels=["Fail","Pass"])
plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()
