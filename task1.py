import pandas as pd

df = pd.read_csv('Titanic-Dataset.csv')
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())

import pandas as pd

df = pd.read_csv('Titanic-Dataset.csv')

# 1. Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. Fill missing Embarked with most frequent value (mode)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 3. Drop Cabin (too many nulls) and unhelpful text/ID columns
df = df.drop(columns=['Cabin', 'PassengerId', 'Name', 'Ticket'])

print("Missing values left:")
print(df.isnull().sum())
import pandas as pd

df = pd.read_csv('Titanic-Dataset.csv')

# Handling missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin', 'PassengerId', 'Name', 'Ticket'])

# Converting categorical text into numbers
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True, dtype=int)

print("All columns are now numbers:")
print(df.head())
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Titanic-Dataset.csv')

# Handling missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin', 'PassengerId', 'Name', 'Ticket'])

# Converting categorical text into numbers
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True, dtype=int)

# Saving boxplot BEFORE removing outliers
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=df['Age'], ax=axes[0], color='skyblue').set_title('Age (Before)')
sns.boxplot(y=df['Fare'], ax=axes[1], color='salmon').set_title('Fare (Before)')
plt.tight_layout()
plt.savefig('outliers_before.png')
plt.close()

# Removing outliers using IQR
def remove_outliers(data, col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    return data[(data[col] >= Q1 - 1.5 * IQR) & (data[col] <= Q3 + 1.5 * IQR)]

df = remove_outliers(df, 'Fare')
df = remove_outliers(df, 'Age')

# Saving boxplot AFTER removing outliers
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=df['Age'], ax=axes[0], color='lightgreen').set_title('Age (After)')
sns.boxplot(y=df['Fare'], ax=axes[1], color='lightgreen').set_title('Fare (After)')
plt.tight_layout()
plt.savefig('outliers_after.png')
plt.close()

print("Rows remaining after outlier removal:", len(df))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Titanic-Dataset.csv')

# Handling missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin', 'PassengerId', 'Name', 'Ticket'])

# Converting categorical text into numbers
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True, dtype=int)

# Visualizing & removeing outliers using IQR
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=df['Age'], ax=axes[0], color='skyblue').set_title('Age (Before)')
sns.boxplot(y=df['Fare'], ax=axes[1], color='salmon').set_title('Fare (Before)')
plt.tight_layout()
plt.savefig('outliers_before.png')
plt.close()

def remove_outliers(data, col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    return data[(data[col] >= Q1 - 1.5 * IQR) & (data[col] <= Q3 + 1.5 * IQR)]

df = remove_outliers(df, 'Fare')
df = remove_outliers(df, 'Age')

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=df['Age'], ax=axes[0], color='lightgreen').set_title('Age (After)')
sns.boxplot(y=df['Fare'], ax=axes[1], color='lightgreen').set_title('Fare (After)')
plt.tight_layout()
plt.savefig('outliers_after.png')
plt.close()

# Standardizing numerical features & export
scaler = StandardScaler()
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']
df[num_cols] = scaler.fit_transform(df[num_cols])

df.to_csv('titanic_cleaned.csv', index=False)

print("All done! Final scaled dataset:")
print(df.head())