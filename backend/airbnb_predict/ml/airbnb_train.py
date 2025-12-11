import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import r2_score, mean_squared_error
import settings

# Chargement du dataset
df = pd.read_csv(f"{settings.DATA_PATH}listings.csv")

cols = [
    'neighbourhood_cleansed',
    'property_type',
    'room_type',
    'accommodates',
    'bathrooms',
    'bedrooms',
    'beds',
    'latitude',
    'longitude',
    'price',
    'review_scores_location'
]

df_clean = df[cols].copy()
df_clean = df_clean.drop_duplicates()

# Nettoyage de la colonne price
df_clean['price'] = (
    df_clean['price']
    .astype(str)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
    .astype(float)
)

num_cols = ['accommodates', 'bathrooms', 'bedrooms', 'beds', 'latitude', 'longitude', 'review_scores_location']
for col in num_cols:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

cols_ess = ['neighbourhood_cleansed', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'latitude', 'longitude', 'price']
df_clean = df_clean.dropna(subset=cols_ess)

# Features dérivées
df_clean['beds_per_person'] = df_clean['beds'] / df_clean['accommodates'].replace(0, 1)
df_clean['bathroom_ratio'] = df_clean['bathrooms'] / df_clean['accommodates'].replace(0, 1)

PARIS_LAT, PARIS_LON = 48.8503, 2.3260
df_clean['dist_center'] = ((df_clean['latitude'] - PARIS_LAT)**2 + (df_clean['longitude'] - PARIS_LON)**2) ** 0.5

# Filtrage des valeurs aberrantes
q1, q3 = df_clean['price'].quantile([0.25, 0.75])
IQR = q3 - q1
lower_bound = q1 - 1.5 * IQR
upper_bound = q3 + 1.5 * IQR
df_clean = df_clean[(df_clean['price'] >= lower_bound) & (df_clean['price'] <= upper_bound)]

# Encodage One-Hot
df_clean_final = pd.get_dummies(df_clean, columns=["room_type", "property_type"], drop_first=True, dtype=float)

X = df_clean_final.drop(columns=['price'])
y = df_clean_final['price']

# Transformation log des prix
y_log = np.log1p(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)

# Target Encoding pour le quartier
mean_price_by_neigh = y_train.groupby(X_train['neighbourhood_cleansed']).mean()
X_train['neighbourhood_te'] = X_train['neighbourhood_cleansed'].map(mean_price_by_neigh)
X_test['neighbourhood_te'] = X_test['neighbourhood_cleansed'].map(mean_price_by_neigh)
X_test['neighbourhood_te'].fillna(mean_price_by_neigh.mean(), inplace=True)

X_train = X_train.drop(columns=['neighbourhood_cleansed'])
X_test = X_test.drop(columns=['neighbourhood_cleansed'])

# Encodage des colonnes restantes
X_all = pd.concat([X_train, X_test], keys=["train", "test"])
X_all_enc = pd.get_dummies(X_all, drop_first=True)
X_train_enc = X_all_enc.xs("train")
X_test_enc = X_all_enc.xs("test")

# GridSearchCV pour RandomForest
params = {
    "n_estimators": [100, 200],   # pas besoin de 500
    "max_depth": [None, 10],      # profondeur illimitée ou limitée
    "min_samples_split": [2, 5],  # seuils simples
}


grid = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1),
                    params, cv=3, scoring="r2", verbose=1)

grid.fit(X_train_enc, y_train)

print("Meilleurs paramètres :", grid.best_params_)
print("Score CV (R²) :", grid.best_score_)

# Évaluation finale
best_rf = grid.best_estimator_
y_pred_rf = best_rf.predict(X_test_enc)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print('RandomForest optimisé (log-price)')
print('RMSE :', rmse_rf)
print('R²   :', r2_rf)

# Importance des variables
importances = pd.Series(best_rf.feature_importances_, index=X_train_enc.columns).sort_values(ascending=False)
print(importances.head(10))

#sauvegarde du model
import joblib
joblib.dump(grid, r"E:\mes_projets\predeo\airbnb_predict\airbnb_ai\static\model\airbnb.pkl")
