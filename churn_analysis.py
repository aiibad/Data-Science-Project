import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
# Using the standard Telco Churn format
try:
    df = pd.read_csv('customer_churn_data.csv')
except FileNotFoundError:
    print("Error: customer_churn_data.csv not found.")
    exit()

# 2. Data Cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(['customerID'], axis=1, inplace=True, errors='ignore')

# 3. Exploratory Data Analysis (EDA)
plt.figure(figsize=(10, 6))
sns.countplot(x='Churn', data=df, palette='viridis')
plt.title('Distribution of Customer Churn')
plt.savefig('churn_distribution.png')

# 4. Feature Encoding
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# 5. Model Building
X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
preds = model.predict(X_test)
print("--- Model Performance ---")
print(classification_report(y_test, preds))

# 7. Feature Importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh')
plt.title('Top 10 Drivers of Churn')
plt.savefig('feature_importance.png')
plt.show()