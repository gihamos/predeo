import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import kagglehub
from kagglehub import KaggleDatasetAdapter
import os


def getData() -> pd.DataFrame:
    """cette fonction permet de recuprerer la dataset pour le model depuis le site de kaggle

    Returns:
        pd.DataFrame: retourne un dataframe sur les données d'airbnb de la ville de paris
    """
    try:
        df: pd.DataFrame = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "taisedethse/listining-airbnb-paris",
            "listings"
        )
        return df
    except Exception as e:
        # Log ou afficher l'erreur pour debug
        print(f"Erreur lors du chargement du dataset : {e}")
        return None




# -------------------------------
# 1. Fonction d'entraînement et sauvegarde
# -------------------------------

def train_and_save_model():
    """
    Entraîne un modèle RandomForest sur les données Airbnb et le sauvegarde
    dans le répertoire static/model, avec les colonnes finales et le mapping
    du target encoding des quartiers.
    """
    
    # recupreration de la data
    data=getData()


    # Chargement du dataset
    df = pd.read_csv(data)

    cols = [
        'neighbourhood_cleansed','property_type','room_type','accommodates',
        'bathrooms','bedrooms','beds','latitude','longitude','price','review_scores_location'
    ]
    df_clean = df[cols].drop_duplicates()

    # Nettoyage de la colonne price
    df_clean['price'] = (
        df_clean['price'].astype(str)
        .str.replace('$','',regex=False)
        .str.replace(',','',regex=False)
        .astype(float)
    )

    # Conversion numérique
    num_cols = ['accommodates','bathrooms','bedrooms','beds','latitude','longitude','review_scores_location']
    for col in num_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # Suppression des lignes incomplètes
    cols_ess = ['neighbourhood_cleansed','accommodates','bathrooms','bedrooms','beds','latitude','longitude','price']
    df_clean = df_clean.dropna(subset=cols_ess)

    # Features dérivées
    df_clean['beds_per_person'] = df_clean['beds'] / df_clean['accommodates'].replace(0,1)
    df_clean['bathroom_ratio'] = df_clean['bathrooms'] / df_clean['accommodates'].replace(0,1)

    PARIS_LAT, PARIS_LON = 48.8503, 2.3260
    df_clean['dist_center'] = ((df_clean['latitude']-PARIS_LAT)**2 + (df_clean['longitude']-PARIS_LON)**2)**0.5

    # Filtrage des valeurs aberrantes
    q1, q3 = df_clean['price'].quantile([0.25,0.75])
    IQR = q3-q1
    lower_bound, upper_bound = q1-1.5*IQR, q3+1.5*IQR
    df_clean = df_clean[(df_clean['price']>=lower_bound) & (df_clean['price']<=upper_bound)]

    # Encodage One-Hot
    df_clean_final = pd.get_dummies(df_clean, columns=["room_type","property_type"], drop_first=True, dtype=float)

    X = df_clean_final.drop(columns=['price'])
    y = np.log1p(df_clean_final['price'])  # transformation log

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Target Encoding pour le quartier
    mean_price_by_neigh = y_train.groupby(X_train['neighbourhood_cleansed']).mean()
    X_train['neighbourhood_te'] = X_train['neighbourhood_cleansed'].map(mean_price_by_neigh)
    X_test['neighbourhood_te'] = X_test['neighbourhood_cleansed'].map(mean_price_by_neigh)
    X_test['neighbourhood_te'].fillna(mean_price_by_neigh.mean(), inplace=True)

    X_train = X_train.drop(columns=['neighbourhood_cleansed'])
    X_test = X_test.drop(columns=['neighbourhood_cleansed'])

    # Encodage final
    X_all = pd.concat([X_train, X_test], keys=["train","test"])
    X_all_enc = pd.get_dummies(X_all, drop_first=True)
    X_train_enc = X_all_enc.xs("train")
    X_test_enc = X_all_enc.xs("test")

    # GridSearchCV pour RandomForest
    params = {"n_estimators":[100,200], "max_depth":[None,10], "min_samples_split":[2,5]}
    grid = GridSearchCV(RandomForestRegressor(random_state=42,n_jobs=-1), params, cv=3, scoring="r2", verbose=1)
    grid.fit(X_train_enc, y_train)

    # Évaluation finale
    best_rf = grid.best_estimator_
    y_pred_rf = best_rf.predict(X_test_enc)
    rmse_rf = np.sqrt(mean_squared_error(y_test,y_pred_rf))
    r2_rf = r2_score(y_test,y_pred_rf)

    print("Meilleurs paramètres :", grid.best_params_)
    print("Score CV (R²) :", grid.best_score_)
    print('RMSE :', rmse_rf)
    print('R²   :', r2_rf)

    # Sauvegarde du modèle + colonnes + mapping quartier
    model=os.path.abspath("static/model/airbnb.pkl")
    joblib.dump({
        "model": grid,
        "columns": X_train_enc.columns,
        "neigh_mapping": mean_price_by_neigh
    }, model)

    print("Modèle et pipeline sauvegardés.")


# -------------------------------
# 2. Fonction de prédiction
# -------------------------------
def load_and_predict(input_vector):
    """
    Charge le modèle sauvegardé et fait une prédiction.
    Reproduit le pipeline de préparation pour garantir la compatibilité.
    """
    model_path=os.path.abspath("static/model/airbnb.pkl")
    if not os.path.exists(model_path):
        train_and_save_model()
     
    # Charge le modèle et les infos sauvegardées
    saved = joblib.load( model_path)
    model = saved["model"]
    expected_cols = saved["columns"]
    neigh_mapping = saved["neigh_mapping"]

    # Conversion en DataFrame
    if isinstance(input_vector, dict):
        df = pd.DataFrame([input_vector])
    else:
        df = input_vector.copy()

    # Calcul des features dérivées
    df["beds_per_person"] = df["beds"] / df["accommodates"].replace(0, 1)
    df["bathroom_ratio"] = df["bathrooms"] / df["accommodates"].replace(0, 1)

    PARIS_LAT, PARIS_LON = 48.8503, 2.3260
    df["dist_center"] = ((df["latitude"] - PARIS_LAT)**2 + (df["longitude"] - PARIS_LON)**2)**0.5

    # Target encoding du quartier
    df["neighbourhood_te"] = df["neighbourhood_cleansed"].map(neigh_mapping)
    df["neighbourhood_te"].fillna(neigh_mapping.mean(), inplace=True)

    # Supprimer la colonne brute
    df = df.drop(columns=["neighbourhood_cleansed"])

    # Encodage One-Hot
    df_enc = pd.get_dummies(df, columns=["room_type","property_type"], drop_first=True, dtype=float)

    # Réordonner les colonnes pour correspondre au modèle
    for col in expected_cols:
        if col not in df_enc.columns:
            df_enc[col] = 0
    df_enc = df_enc[expected_cols]

    # Prédiction
    y_pred_log = model.predict(df_enc)
    y_pred = np.expm1(y_pred_log)

    return y_pred


# -------------------------------
# 3. Test des fonctions
# -------------------------------
if __name__ == "__main__":
    # Étape 1 : entraîner et sauvegarder le modèle
   # train_and_save_model()

    # Étape 2 : créer un exemple fictif pour tester la prédiction
    exemple = {
        "neighbourhood_cleansed": "Paris Centre",
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
        "accommodates": 1,
        "bathrooms": 0,
        "bedrooms": 1,
        "beds": 1,
        "latitude": 1.8566,
        "longitude": 1.3522,
        "review_scores_location": 9.0
    }

    # Étape 3 : prédire le prix
    prediction = load_and_predict(exemple)
    print("Prix prédit :", prediction[0])