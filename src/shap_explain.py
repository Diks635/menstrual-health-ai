import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/menstrual_data.csv")

# Encode categorical columns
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

# Features and target
X = df.drop(["Condition", "Next_Period_Days"], axis=1)

y = df["Condition"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier()

model.fit(X_train, y_train)

# SHAP explainer
explainer = shap.Explainer(model, X_train)

shap_values = explainer(X_test)

# Save SHAP graph
shap.plots.bar(shap_values[:, :, 3], show=False)

plt.savefig(
    "outputs/shap_graphs/pcos_bar.png",
    bbox_inches='tight'
)

print("SHAP graph saved successfully")