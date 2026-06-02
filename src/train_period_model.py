import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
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

X = df.drop(["Condition", "Next_Period_Days"], axis=1)

y = df["Next_Period_Days"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

period_model = LinearRegression()

period_model.fit(X_train, y_train)

predictions = period_model.predict(X_test)

print(predictions[:5])

joblib.dump(period_model, "models/period_model.pkl")