# Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 2: Load Dataset
df = pd.read_csv('/Users/Shreeraksha/Downloads/train.csv')

print("First 5 Rows of Dataset:")
print(df.head())

print("\nTotal Rows and Columns:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

# Step 3: Data Exploration
print("\nMissing Values:")
print(df.isnull().sum())

print("\nSurvival Count:")
print(df['Survived'].value_counts())

# Step 4: Select Important Columns
df = df[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']]

# Step 5: Handle Missing Values
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Step 6: Convert Categorical Data to Numeric
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Step 7: Define Input (X) and Output (y)
X = df[['Pclass', 'Sex', 'Age', 'Fare']]
y = df['Survived']

# Step 8: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 9: Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 10: Make Predictions
y_pred = model.predict(X_test)

# Step 11: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Step 12: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Step 13: Display Confusion Matrix as Heatmap
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
