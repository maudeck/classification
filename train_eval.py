"""
train_eval.py
Script d'entraînement, comparaison avec Scikit-Learn et évaluation.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

from features import parcourir_dataset
from models import MaxMinorityDecisionTree, MaxMinorityRandomForest


# =============================================================================
# CONSTANTES
# =============================================================================

FICHIER_CARACTERISTIQUES = "caracteristiques_feuilles.csv"
FICHIER_MEILLEUR_MODELE = "meilleur_modele.pkl"
FICHIER_SCALER = "scaler.pkl"
TEST_SIZE = 0.2
RANDOM_STATE = 42
COLONNES_FEATURES = ["pct_rouille", "rugosite", "densite_taches_centre_bords"]


# =============================================================================
# FONCTION PRINCIPALE
# =============================================================================

def evaluer_modele(y_true, y_pred, nom_modele):
    """
    Calcule et affiche les métriques pour un modèle.
    
    Parameters:
    -----------
    y_true : np.ndarray
        Labels réels
    y_pred : np.ndarray
        Labels prédits
    nom_modele : str
        Nom du modèle à afficher
    
    Returns:
    --------
    dict
        Dictionnaire avec les métriques
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    
    print(f"\n{'='*50}")
    print(f"Modèle : {nom_modele}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Précision : {prec:.4f}")
    print(f"  Rappel    : {rec:.4f}")
    print(f"{'='*50}")
    
    return {
        "Modèle": nom_modele,
        "Accuracy": round(acc, 4),
        "Précision": round(prec, 4),
        "Rappel": round(rec, 4)
    }


def main():
    """
    Fonction principale : chargement des données, entraînement, comparaison et sauvegarde.
    """
    # =========================================================================
    # 1. CHARGEMENT DES DONNÉES
    # =========================================================================
    print("Chargement des données...")
    
    if Path(FICHIER_CARACTERISTIQUES).exists():
        df = pd.read_csv(FICHIER_CARACTERISTIQUES)
        print(f"Données chargées depuis '{FICHIER_CARACTERISTIQUES}' ({len(df)} échantillons).")

        if not all(col in df.columns for col in COLONNES_FEATURES):
            print("Colonnes de features obsolètes détectées. Ré-extraction depuis les images...")
            df = parcourir_dataset("dataset")
            df.to_csv(FICHIER_CARACTERISTIQUES, index=False)
            print(f"Données ré-extraites et sauvegardées dans '{FICHIER_CARACTERISTIQUES}'.")
    else:
        print("Fichier de caractéristiques non trouvé. Extraction depuis les images...")
        df = parcourir_dataset("dataset")
        df.to_csv(FICHIER_CARACTERISTIQUES, index=False)
        print(f"Données extraites et sauvegardées dans '{FICHIER_CARACTERISTIQUES}'.")
    
    if len(df) == 0:
        raise ValueError("Aucune donnée disponible. Vérifiez le dossier 'dataset/'.")
    
    print(f"\nRépartition des classes :\n{df['label_malade'].value_counts()}")
    
    # =========================================================================
    # 2. PRÉPARATION DES DONNÉES
    # =========================================================================
    X = df[COLONNES_FEATURES].values
    y = df["label_malade"].values.astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # =========================================================================
    # 3. ENTRAÎNEMENT ET ÉVALUATION DES 4 MODÈLES
    # =========================================================================
    resultats = []
    
    # -------- Modèle 1 : Arbre From Scratch (Max-Minority) --------
    print("\nEntraînement de l'Arbre Max-Minority (From Scratch)...")
    arbre_scratch = MaxMinorityDecisionTree(max_profondeur=5)
    arbre_scratch.fit(X_train_scaled, y_train)
    y_pred_arbre_scratch = arbre_scratch.predict(X_test_scaled)
    resultats.append(evaluer_modele(y_test, y_pred_arbre_scratch, "Arbre Max-Minority (From Scratch)"))
    
    # -------- Modèle 2 : Random Forest From Scratch (Max-Minority) --------
    print("\nEntraînement du Random Forest Max-Minority (From Scratch)...")
    rf_scratch = MaxMinorityRandomForest(n_arbres=15, max_profondeur=5)
    rf_scratch.fit(X_train_scaled, y_train)
    y_pred_rf_scratch = rf_scratch.predict(X_test_scaled)
    resultats.append(evaluer_modele(y_test, y_pred_rf_scratch, "Random Forest Max-Minority (From Scratch)"))
    
    # -------- Modèle 3 : DecisionTreeClassifier Scikit-Learn --------
    print("\nEntraînement de DecisionTreeClassifier (Scikit-Learn)...")
    arbre_sklearn = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=RANDOM_STATE)
    arbre_sklearn.fit(X_train_scaled, y_train)
    y_pred_arbre_sklearn = arbre_sklearn.predict(X_test_scaled)
    resultats.append(evaluer_modele(y_test, y_pred_arbre_sklearn, "DecisionTreeClassifier (Scikit-Learn)"))
    
    # -------- Modèle 4 : RandomForestClassifier Scikit-Learn --------
    print("\nEntraînement de RandomForestClassifier (Scikit-Learn)...")
    rf_sklearn = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    rf_sklearn.fit(X_train_scaled, y_train)
    y_pred_rf_sklearn = rf_sklearn.predict(X_test_scaled)
    resultats.append(evaluer_modele(y_test, y_pred_rf_sklearn, "RandomForestClassifier (Scikit-Learn)"))
    
    # =========================================================================
    # 4. TABLEAU COMPARATIF FINAL
    # =========================================================================
    print("\n\n" + "="*60)
    print("TABLEAU COMPARATIF FINAL")
    print("="*60)
    
    df_resultats = pd.DataFrame(resultats)
    df_resultats = df_resultats.sort_values("Accuracy", ascending=False).reset_index(drop=True)
    
    # Affichage formaté
    print(f"\n{'Modèle':<45} {'Accuracy':>10} {'Précision':>10} {'Rappel':>10}")
    print("-" * 80)
    for _, row in df_resultats.iterrows():
        print(f"{row['Modèle']:<45} {row['Accuracy']:>10.4f} {row['Précision']:>10.4f} {row['Rappel']:>10.4f}")
    
    print("="*60)
    
    # =========================================================================
    # 5. SAUVEGARDE DU MEILLEUR MODÈLE
    # =========================================================================
    meilleur_nom = df_resultats.iloc[0]["Modèle"]
    print(f"\nMeilleur modèle : {meilleur_nom}")
    
    if "From Scratch" in meilleur_nom:
        if "Random Forest" in meilleur_nom:
            modele_a_sauver = rf_scratch
        else:
            modele_a_sauver = arbre_scratch
        nom_fichier_modele = "meilleur_modele_from_scratch.pkl"
    else:
        if "RandomForest" in meilleur_nom:
            modele_a_sauver = rf_sklearn
        else:
            modele_a_sauver = arbre_sklearn
        nom_fichier_modele = FICHIER_MEILLEUR_MODELE
    
    with open(nom_fichier_modele, "wb") as f:
        pickle.dump(modele_a_sauver, f)
    print(f"Meilleur modèle sauvegardé dans : {nom_fichier_modele}")
    
    with open(FICHIER_SCALER, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler sauvegardé dans : {FICHIER_SCALER}")
    
    # Sauvegarde du tableau comparatif
    df_resultats.to_csv("resultats_comparatifs.csv", index=False)
    print("Résultats sauvegardés dans : resultats_comparatifs.csv")
    
    return df_resultats


if __name__ == "__main__":
    main()
