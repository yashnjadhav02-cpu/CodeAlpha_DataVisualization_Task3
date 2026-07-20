import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set(style="whitegrid")

# Load Dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Create Output Folder Automatically
import os
os.makedirs("output", exist_ok=True)

print(df.head())

# -------------------------------
# 1. Survival Count
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("output/survival_count.png")
plt.show()

# -------------------------------
# 2. Survival by Gender
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.savefig("output/gender_survival.png")
plt.show()

# -------------------------------
# 3. Age Distribution
# -------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("output/age_distribution.png")
plt.show()

# -------------------------------
# 4. Passenger Class Distribution
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class")
plt.savefig("output/passenger_class.png")
plt.show()

# -------------------------------
# 5. Fare Distribution
# -------------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.savefig("output/fare_distribution.png")
plt.show()

# -------------------------------
# 6. Correlation Heatmap
# -------------------------------
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("output/correlation_heatmap.png")
plt.show()

# -------------------------------
# 7. Embarked Count
# -------------------------------
plt.figure(figsize=(6,5))
sns.countplot(x="Embarked", data=df)
plt.title("Passengers by Embarked Port")
plt.savefig("output/embarked_count.png")
plt.show()

# -------------------------------
# 8. Pair Plot
# -------------------------------
sns.pairplot(df[["Survived","Age","Fare","Pclass"]].dropna())
plt.savefig("output/pairplot.png")
plt.show()

print("\nAll charts have been saved in the output folder.")