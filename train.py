import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report
import joblib

df = pd.read_csv("diabetes.csv")
target = "Outcome"
X = df.drop(columns=[target])
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
num_cols = X_train.columns.tolist()
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
preprocessor = ColumnTransformer([("num", num_transformer, num_cols)])
pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42))
])


pipeline.fit(X_train, y_train)

y_prob = pipeline.predict_proba(X_test)[:, 1]
y_pred = pipeline.predict(X_test)
try:
    print("AUC:", roc_auc_score(y_test, y_prob))
except:
    print("AUC could not be calculated (small sample).")
print(classification_report(y_test, y_pred))

# 7. Save
joblib.dump(pipeline, "rf_pipeline.joblib")
print("Saved model -> rf_pipeline.joblib")
