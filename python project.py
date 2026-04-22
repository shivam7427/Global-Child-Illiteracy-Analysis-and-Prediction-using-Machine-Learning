import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

# ------------------- Load Dataset -------------------
data = pd.read_csv(r"C:/Users/sarit/Downloads/archive/child_illiteracy_by_country.csv")

print(data.head())

# ------------------- Basic Info -------------------
print("\nNull Values:\n", data.isnull().sum())
print("\nDataset Info:")
print(data.info())

print("\nDescriptive Statistics:")
print(data.describe())

# ------------------- Objective 1 -------------------
# Top 5 countries with highest illiteracy

illiteracy = data.groupby("country")["est_illiterate_children_millions"].mean().sort_values()

plt.figure(figsize=(10,6))
plt.pie(illiteracy.tail(5), labels=illiteracy.tail(5).index, autopct='%1.1f%%')
plt.title("Top 5 Countries with Highest Child Illiteracy")
plt.show()

# ------------------- Objective 2 -------------------
# Compare Learning Poverty vs Completion Rate

compare_data = data.groupby("country")[["learning_poverty_pct", "primary_completion_rate_pct"]].mean()

compare_data.plot(kind='bar', figsize=(12,6))
plt.title("Learning Poverty vs Primary Completion Rate")
plt.ylabel("Percentage")
plt.xticks(rotation=45)
plt.show()

# ------------------- Objective 3 -------------------
# Distribution of Illiteracy

plt.figure(figsize=(8,5))
sns.histplot(data["est_illiterate_children_millions"], bins=15, kde=True)
plt.title("Distribution of Illiterate Children")
plt.show()

# ------------------- Objective 4 -------------------
# Correlation Heatmap

numeric_data = data.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ------------------- Normalization -------------------

scaler = MinMaxScaler()
num_cols = numeric_data.columns

data[num_cols] = scaler.fit_transform(data[num_cols])

print("\nAfter Normalization:")
print(data.head())

# ------------------- Objective 5 -------------------
# Scatter Plot

plt.figure(figsize=(8,5))
sns.scatterplot(data=data, x="govt_education_spending_pct_gdp", y="est_illiterate_children_millions")
plt.title("Education Spending vs Illiteracy")
plt.show()

# ------------------- Linear Regression -------------------

x = data[['govt_education_spending_pct_gdp']]
y = data[['est_illiterate_children_millions']]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

# Prediction
sample = pd.DataFrame({'govt_education_spending_pct_gdp':[5]})
prediction = model.predict(sample)

print("\nPredicted Illiterate Children (millions):", prediction)

# Plot Regression Line
plt.scatter(x, y)
plt.plot(x, model.predict(x), color='red')
plt.xlabel("Education Spending (% GDP)")
plt.ylabel("Illiterate Children (millions)")
plt.title("Regression Line")
plt.show()

# ------------------- Evaluation -------------------

pred = model.predict(x_test)

mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("\nMean Squared Error:", mse)
print("R2 Score:", r2)
