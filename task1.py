import pandas as pd
df = pd.read_csv("data.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
df['Sex'] = df['Sex'].map({'male':0, 'female':1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df[['Age','Fare']] = scaler.fit_transform(df[['Age','Fare']])
import seaborn as sns
import matplotlib.pyplot as plt
sns.boxplot(df['Fare'])
plt.show()
df.to_csv("cleaned_data.csv", index=False)
