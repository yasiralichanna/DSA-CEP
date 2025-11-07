# === Task 2: Pandas Analysis & Matplotlib Visualization ===
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("StudentsPerformance.csv")
df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

# 2a) Group by gender
grouped = df.groupby("gender")[["math_score", "reading_score", "writing_score"]].mean().round(2)
print(grouped)

# 2b) Plot bar chart
ax = grouped.plot(kind="bar", figsize=(8,5), rot=0)
ax.set_ylabel("Average Score")
ax.set_title("Average Scores by Gender")
plt.tight_layout()
plt.show()

# 2c) Aggregation technique: groupby + mean
