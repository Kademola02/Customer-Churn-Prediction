import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/telco_churn.csv')

# 1. Target distribution
print("=== Churn distribution ===")
print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True) * 100)

# 2. Basic info
print("\n=== Data types & nulls ===")
print(df.info())

# 3. TotalCharges check (known to have hidden blanks)
print("\n=== TotalCharges dtype issue ===")
print(df['TotalCharges'].dtype)
print("Non-numeric rows:", df[pd.to_numeric(df['TotalCharges'], errors='coerce').isna()].shape[0])

# 4. Plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

sns.countplot(data=df, x='Churn', ax=axes[0,0])
axes[0,0].set_title('Churn Count')

sns.boxplot(data=df, x='Churn', y='tenure', ax=axes[0,1])
axes[0,1].set_title('Tenure vs Churn')

sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[1,0])
axes[1,0].set_title('MonthlyCharges vs Churn')

sns.countplot(data=df, x='Contract', hue='Churn', ax=axes[1,1])
axes[1,1].set_title('Contract Type vs Churn')
axes[1,1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=100)
print("\nSaved plot to eda_overview.png")
