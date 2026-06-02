import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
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

y = df["Condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

joblib.dump(model, "models/condition_model.pkl")