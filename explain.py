import joblib
import shap
import matplotlib.pyplot as plt

from preprocess import load_and_clean, encode_and_split

df = load_and_clean()
X_train, X_test, y_train, y_test, scaler = encode_and_split(df)

model = joblib.load('model_random_forest.pkl')

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

shap_values_churn = shap_values[:, :, 1]

shap.summary_plot(shap_values_churn, X_test, show=False)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=100, bbox_inches='tight')
print("Saved SHAP summary plot to shap_summary.png")

plt.figure()
shap.summary_plot(shap_values_churn, X_test, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig('shap_importance.png', dpi=100, bbox_inches='tight')
print("Saved SHAP importance plot to shap_importance.png")
