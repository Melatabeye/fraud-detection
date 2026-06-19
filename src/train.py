from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from data_processing import load_data, preprocess

print("Loading data...")

df = load_data("data/raw/Fraud_Data.csv")

df = preprocess(df)

print("Data loaded:", df.shape)

# Features and target
X = df.drop(
    columns=[
        "class",
        "signup_time",
        "purchase_time",
        "device_id"
    ]
)

y = df["class"]

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

print("After SMOTE:")
print(y_train.value_counts())
print("Training model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)
import pandas as pd

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

print(feature_importance.sort_values(
    by="Importance",
    ascending=False
).head(10))
print("Predicting...")

pred = model.predict(X_test)
pred_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, pred_prob)

print("\nROC-AUC Score:", roc_auc)
print("\nClassification Report:\n")

print(classification_report(y_test, pred))
print(df.dtypes)