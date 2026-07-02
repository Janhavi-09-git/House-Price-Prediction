# %%
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, r2_score

# %%
df = pd.read_csv("train.csv")

# %%
df.head()

# %%
df.shape


# %%
df.info()

# %%
df.describe()

# %%
df.isnull().sum()

# %%
df.columns

# %%
numeric_cols = df.select_dtypes(include=["number"]).columns

# %%
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# %%
df = pd.get_dummies(df, drop_first=True)

# %%
plt.figure(figsize=(15,10))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# %%
plt.figure(figsize=(8,5))
sns.histplot(df["SalePrice"], kde=True)

plt.title("Distribution of Sale Price")
plt.xlabel("Sale Price")
plt.show()

# %%
plt.figure(figsize=(8,5))
sns.scatterplot(x=df["GrLivArea"], y=df["SalePrice"])

plt.title("Living Area vs Sale Price")
plt.show()

# %%
X = df.drop("SalePrice", axis=1)

y = df["SalePrice"]

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# %%
lr = LinearRegression()

lr.fit(X_train, y_train)

# %%
lr_pred = lr.predict(X_test)

# %%
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)

print("Linear Regression")
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# %%
dt = DecisionTreeRegressor(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))
dt_r2 = r2_score(y_test, dt_pred)

print("Decision Tree")
print("RMSE:", dt_rmse)
print("R2 Score:", dt_r2)

# %%
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

print("Random Forest")
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# %%
results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "RMSE": [
        lr_rmse,
        dt_rmse,
        rf_rmse
    ],
    "R2 Score": [
        lr_r2,
        dt_r2,
        rf_r2
    ]
})

results

# %%
plt.figure(figsize=(8,5))

sns.barplot(data=results, x="Model", y="RMSE")

plt.title("RMSE Comparison")

plt.show()

# %%
import joblib

joblib.dump(rf, "house_price_model.pkl")

# %%
model = joblib.load("house_price_model.pkl")


