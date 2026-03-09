Skincare Product Feature Selection (SelectKBest)

Predicting user ratings for skincare products using univariate 
feature selection with SelectKBest on a synthetic interactions + products dataset.

This project is part of my feature selection assignment and demonstrates a 
full pipeline: data loading, feature engineering, univariate feature selection, 
and training a regression model on the selected features.
 
Project Overview:

Combines two CSV files:

interactions.csv — User_ID, Product_ID, User_Rating

products.csv — Product_ID, Brand, Price, Ingredients

Engineers features:

Numeric: User_ID, Product_ID, Price

Categorical: one‑hot encodings for Brand

Binary ingredient flags (e.g., ceramides)

Applies univariate feature selection with SelectKBest (f_regression) to select top‑k features.

Trains a RandomForestRegressor on the selected features and evaluates using Mean Squared Error (MSE).

 Dataset:
interactions.csv

User_ID – user identifier

Product_ID – product identifier

User_Rating – rating given by the user (regression target)

products.csv

Product_ID – product identifier (join key)

Brand – skincare brand (e.g., BudgetBeauty, ClinicalSkin, DermaCare, InfluenceX, LuxuryGlow)

Price – product price

Ingredients – concatenated active ingredients (e.g., Ceramides HyaluronicAcid Retinol)

These two files are merged on Product_ID to build a single modeling dataframe.

Methods:

Feature Engineering
Merge interactions and products on Product_ID.

Create ingredient dummy features from Ingredients using str.get_dummies(), 
then keep and rename a subset (e.g. Ceramides → ceramides).

One‑hot encode Brand using pd.get_dummies with a Brand_ prefix.

Build the final feature matrix X with:

User_ID, Product_ID, Price

Brand dummies

Ingredient dummy columns

Target variable: y = User_Rating.

Univariate Feature Selection
Use sklearn.feature_selection.SelectKBest with f_regression.

Set k=7 to select the top 7 most predictive features for user rating.

Inspect:

Selected feature names

Their univariate scores

Modeling
Train/test split (e.g. 80/20).

Train a RandomForestRegressor on the selected features only.

Evaluate on the test set using Mean Squared Error (MSE).

How to Run:

Prerequisites
Python 3.9

Virtual environment 

Required libraries:

pandas

scikit-learn

 Key Results:

After feature engineering, the model uses 10 features.

SelectKBest (with k=7) selected:

Price

All brand dummy variables

Ingredient flag ceramides

These features showed the highest univariate relationship with User_Rating.

A Random Forest trained on only these 7 features achieves a test MSE 
around 0.44 (exact value may vary slightly due to randomness).

 Project Structure:

text
.
├── Feature_selection.py     # Main script: feature engineering, SelectKBest, model training
├── interactions.csv         # User–product–rating data
├── products.csv             # Product meta-data (brand, price, ingredients)
└── README.md                # Project documentation

Future Improvements:

we can Try different k values and compare performance (e.g. k=5 vs k=7 vs k='all').

Experiment with other feature selection methods:

SelectPercentile

Model-based selection (SelectFromModel)

Recursive Feature Elimination (RFE)

Swap RandomForestRegressor for other models (e.g. Gradient Boosting, XGBoost) and compare results.

Extend ingredient feature engineering (e.g. more actives, interactions between ingredients).

References: 

Scikit‑learn documentation: Feature Selection (SelectKBest, f_regression, f_classif)

Pandas documentation: get_dummies, str.get_dummies for one‑hot encoding

