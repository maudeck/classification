# Diagnostic Rouille Polysora sur Maïs

Application web Streamlit pour diagnostiquer la Rouille Polysora sur des feuilles de maïs à partir de leur **pourcentage de rouille**, **rugosité** et **excentricité**.

---

## Prérequis

- Python 3.10+
- `pip`
- Un navigateur web

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Entraînement du modèle

### 1. Ajouter des images au dataset

Placez vos photos de feuilles de maïs dans les dossiers correspondants :

- **`dataset/saines/`** — feuilles saines
- **`dataset/malades/`** — feuilles atteintes de Rouille Polysora

Formats acceptés : `.png`, `.jpg`, `.jpeg`

> L'application peut aussi **auto-étiqueter** les images que vous uploadez (voir section ci-dessous).

### 2. Lancer l'entraînement

```bash
python train_eval.py
```

Ce script extrait les caractéristiques des images, entraîne 4 modèles et sauvegarde le meilleur dans `meilleur_modele.pkl` et `scaler.pkl`.

---

## Lancer l'application

```bash
streamlit run app.py
```

### Fonctionnalités

1. **Ajout au dataset** — uploadez une feuille, le code l'analyse et la range automatiquement dans `dataset/saines/` ou `dataset/malades/` selon le label que vous choisissez.
2. **Diagnostic automatique** — uploadez n'importe quelle image de feuille de maïs :
   - Sans modèle : diagnostic basé sur le seuil de pourcentage de rouille (> 3% → malade).
   - Avec modèle entraîné : prédiction via l'arbre de décision ou la Random Forest.
3. **Galerie d'historique** — toutes les images uploadées sont affichées avec leur diagnostic.

---

## Structure du projet

| Fichier | Rôle |
|---------|------|
| `app.py` | Interface Streamlit |
| `train_eval.py` | Entraînement et évaluation des modèles |
| `features.py` | Extraction des caractéristiques (pct_rouille, rugosité, excentricité) |
| `models.py` | Implémentation des modèles From Scratch |
| `dataset/` | Images du dataset (saines / malades) |
| `uploads/` | Images uploadées via l'appli |
