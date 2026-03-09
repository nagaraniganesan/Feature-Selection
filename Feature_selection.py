import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# 1. Load data
inter = pd.read_csv("interactions.csv")   # User_ID, Product_ID, User_Rating
prod = pd.read_csv("products.csv")        # Product_ID, Brand, Price, Ingredients

# 2. Merge on Product_ID
df = inter.merge(prod, on="Product_ID", how="left")

# 3. Ingredient dummies (no separator needed for this dataset)
ingredients_dummies = df["Ingredients"].str.get_dummies()

wanted = ["Ceramides", "HyaluronicAcid", "Retinol", "SalicylicAcid", "VitaminC"]
present = [c for c in wanted if c in ingredients_dummies.columns]
ingredients_dummies = ingredients_dummies[present]

rename_map = {
    "Ceramides": "ceramides",
    "HyaluronicAcid": "hyaluronic_acid",
    "Retinol": "retinol",
    "SalicylicAcid": "salicylic_acid",
    "VitaminC": "vitamin_c",
}
ingredients_dummies = ingredients_dummies.rename(columns=rename_map)

# 4. Brand one‑hot
brand_dummies = pd.get_dummies(df["Brand"], prefix="Brand")

# 5. Final X, y
X = pd.concat([
    df[["User_ID", "Product_ID", "Price"]],
    brand_dummies,
    ingredients_dummies
], axis=1)

y = df["User_Rating"]

print("Total features:", X.shape[1])
print("Feature names:", X.columns.tolist())

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. SelectKBest with k=7
selector = SelectKBest(score_func=f_regression, k=7)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

selected_mask = selector.get_support()
selected_features = X.columns[selected_mask]
selected_scores = selector.scores_[selected_mask]

print("Selected top-7 features:", selected_features.tolist())
print("Scores for selected features:", selected_scores)

# 8. Simple model
model = RandomForestRegressor(random_state=42)
model.fit(X_train_sel, y_train)
y_pred = model.predict(X_test_sel)
mse = mean_squared_error(y_test, y_pred)
print("Test MSE with top-7 features:", mse)
