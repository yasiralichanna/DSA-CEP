
# === Task 1: MongoDB Storage and Aggregation ===
import pandas as pd
from pymongo import MongoClient

# 1a) Import dataset into MongoDB
csv_path = "StudentsPerformance.csv"   # ensure the file is in your working folder
client = MongoClient("mongodb://localhost:27017")
db = client["studentsdb"]
col = db["students"]

# Read CSV and normalize column names
df = pd.read_csv(csv_path)
df.columns = [c.strip().replace(" ", "_").replace("-", "_").lower() for c in df.columns]

# Re-insert clean data
col.drop()
records = df.to_dict(orient="records")
col.insert_many(records)
print("Inserted", col.count_documents({}), "documents")

# 1b) Aggregation pipeline
pipeline = [
    {"$group": {
        "_id": "$parental_level_of_education",
        "avgMathScore": {"$avg": "$math_score"},
        "count": {"$sum": 1}
    }},
    {"$project": {
        "_id": 0,
        "parental_level_of_education": "$_id",
        "avgMathScore": {"$round": ["$avgMathScore", 2]},
        "count": 1
    }},
    {"$sort": {"avgMathScore": -1}}
]

agg_df = pd.DataFrame(list(col.aggregate(pipeline)))
print("\nAverage math score by parental education:\n")
print(agg_df)
