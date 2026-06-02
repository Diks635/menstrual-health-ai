import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/menstrual_data.csv")
le = LabelEncoder()

categorical_cols = [
    "Mood",
    "Flow_Level",
    "Fatigue",
    "Irregular_Cycle",
    "Hormonal_Level",
    "Stress",
    "Diet_Quality",
    "Condition"
]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print(df.head())