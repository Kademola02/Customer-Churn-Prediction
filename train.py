from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

from preprocess import load_and_clean, encode_and_split

df = load_and_clean()
X_train, X_test, y_train, y_test, scaler = encode_and_split(df)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
}

results = {}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    results[name] = auc

    print(f"\n=== {name} ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

    joblib.dump(model, f"model_{name.replace(' ', '_').lower()}.pkl")

joblib.dump(scaler, 'scaler.pkl')
joblib.dump(list(X_train.columns), 'feature_columns.pkl')

print("\n=== Summary (ROC-AUC) ===")
for name, auc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{name}: {auc:.4f}")
