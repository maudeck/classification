# Explication du système de diagnostic de Rouille Polysora

---

## 1. Comment lancer l'application et accéder à l'interface ?

L'application utilise **Streamlit**, un framework Python pour créer des applications web de données.

### Commande de lancement
```bash
streamlit run app.py
```

### Adresse d'accès : `http://localhost:8501/`

- **`localhost`** : signifie que le serveur tourne sur **votre propre machine** (pas sur Internet). C'est une adresse locale réservée à l'ordinateur lui-même.
- **`8501`** : c'est le **port** par défaut utilisé par Streamlit. Un port est une "porte" virtuelle par laquelle les données transitent entre le serveur et votre navigateur.
- Quand Streamlit démarre, il lance un **serveur web local** qui écoute sur le port 8501. Votre navigateur se connecte alors à `http://localhost:8501/` pour afficher l'interface.

> Si le port 8501 est déjà occupé, Streamlit vous proposera automatiquement un autre port (ex: `8502`).

---

## 2. Modules et bibliothèques utilisés

| Module | Rôle |
|--------|------|
| `streamlit` | Création de l'interface web (upload d'image, affichage des résultats, galerie) |
| `cv2` (OpenCV) | Traitement d'images : conversion de couleurs, masques couleur, calcul de contours, gradients Sobel |
| `numpy` | Calculs matriciels et manipulations de tableaux pour les images et les features |
| `pandas` | Chargement et sauvegarde des données CSV (caractéristiques extraites) |
| `pickle` | Sérialisation et chargement du modèle entraîné et du scaler |
| `PIL` (Pillow) | Chargement et affichage des images dans l'interface Streamlit |
| `sklearn` (scikit-learn) | StandardScaler, DecisionTreeClassifier, RandomForestClassifier pour comparer avec nos modèles |
| `os`, `pathlib`, `datetime`, `time` | Gestion des fichiers, horodatage, dossiers |

---

## 3. Comment le système détermine si une feuille est saine ou malade

### Principe général

Le système analyse chaque image en extrayant **3 caractéristiquesnumériques** (features) :

1. **Pourcentage de rouille (`pct_rouille`)** : proportion de pixels jaunes/orangés (couleur de la rouille) par rapport à la surface totale de la feuille.
2. **Rugosité (`rugosite`)** : variance du gradient Sobel (mesure la texture / aspérités de la feuille).
3. **Excentricité (`excentricite`)** : mesure l'écartement des axes principaux du contour de la feuille (0 = cercle parfait, 1 = très allongé).

### Sans modèle pré-entraîné (diagnostic automatique)

```python
if pct_rouille > 3.0:
    y_pred = 1   # Malade
else:
    y_pred = 0   # Saine
```

- **Seuil choisi : 3%**
  - En dessous de 3% de surface rouillée, on considère que la feuille est **saine** (petites taches possibles sans maladie déclarée).
  - Au-dessus de 3%, la feuille est jugée **malade**.
- La **confiance** est calculée comme suit :
  - Malade : `confiance = min(pct_rouille / 10.0, 1.0)` → plus il y a de rouille, plus on est confiant.
  - Saine : `confiance = 1.0 - (pct_rouille / 10.0)` → plus le pourcentage est bas, plus on est confiant qu'elle est saine.
  - La confiance est plafonnée à **50% minimum** pour éviter des valeurs trop basses.

### Avec modèle entraîné

Deux modèles sont disponibles :

- **Arbre de décision From Scratch (`MaxMinorityDecisionTree`)** : construit un arbre qui maximise la séparation de la classe minoritaire.
- **Random Forest From Scratch (`MaxMinorityRandomForest`)** : ensemble de 15 arbres, vote majoritaire.

Le choix du modèle s'effectue automatiquement selon l'accuracy sur le jeu de test :

- Le script `train_eval.py` compare 4 modèles et sauvegarde le meilleur dans `meilleur_modele.pkl`.
- Au démarrage de `app.py`, le système charge ce modèle s'il existe, sinon il bascule en mode "diagnostic automatique" (seuil 3%).

---

## 4. Architecture du code

```
app.py              ← Interface Streamlit (upload, diagnostic, galerie)
train_eval.py       ← Entraînement, comparaison de 4 modèles, sauvegarde
features.py         ← Extraction des 3 features depuis chaque image
models.py           ← Implémentation From Scratch des arbres
dataset/            ← Dossiers saines/ et malades/ contenant les images
uploads/            ← Images uploadées par l'utilisateur
caracteristiques_feuilles.csv  ← Features extraites (cache)
meilleur_modele.pkl           ← Meilleur modèle sklearn sauvegardé
scaler.pkl                    ← StandardScaler sauvegardé
```

### Flux d'une prédiction

1. **Upload** de l'image par l'utilisateur
2. Sauvegarde dans `uploads/`
3. **Extraction des features** via `features.py` (OpenCV)
4. **Normalisation** avec le scaler si disponible
5. **Prédiction** par le modèle (ou seuil automatique à 3% si pas de modèle)
6. **Affichage** du résultat : Sain / Malade + confiance + caractéristiques

---

## 5. Extrait de features.py : fonctionnement du seuil de rouille

```python
# Masques couleur HSV pour détecter la rouille (jaune-orangé)
masque_rouille = cv2.inRange(image_hsv, (10, 50, 50), (30, 255, 255))
masque_rouille += cv2.inRange(image_hsv, (25, 40, 40), (35, 255, 200))

# Masque vert pour détecter la feuille saine
masque_vert = cv2.inRange(image_hsv, (35, 40, 40), (85, 255, 255))

# Surface de la feuille = union vert + rouille
masque_feuille = cv2.bitwise_or(masque_vert, masque_rouille)

# Pourcentage de rouille
pct_rouille = (pixels_rouille / pixels_totaux_feuille) * 100.0
```

---

## 6. Pourquoi un seuil à 3% ?

C'est un **seuil heuristique** raisonnable pour distinguer :
- Une feuille saine avec quelques taches isolées (< 3%)
- Une feuille contaminée par la Rouille Polysora (> 3%)

Ce seuil peut être ajusté dans `app.py` ligne 180 selon les observations.

---

## 7. Sauvegarde automatique dans le dataset

Dans `app.py`, la fonction `auto_etiqueter_et_sauvegarder` (supprimée pour simplifier, mais logique conservée dans le diagnostic automatique) permettait d'ajouter une image directement au bon dossier (`dataset/saines/` ou `dataset/malades/`) selon la prédiction du système. Cela peut être réactivé si nécessaire pour enrichir le dataset.

---

## 8. Détail des calculs et logique de décision

Cette partie résume exactement comment le programme transforme une image en diagnostic.

### Étape 1 : extraction des 3 valeurs numériques

Chaque image est convertie en trois mesures :

1. `pct_rouille`
2. `rugosite`
3. `excentricite`

Ces 3 nombres forment le vecteur d'entrée du modèle :

```python
X = [[pct_rouille, rugosite, excentricite]]
```

### Étape 2 : calcul du pourcentage de rouille

Le code travaille en espace HSV pour mieux repérer les couleurs.

La logique est :

```python
masque_rouille = zones_orange_jaune_detectees
masque_vert = zones_verts_detectees
masque_feuille = masque_vert OR masque_rouille

pct_rouille = (pixels_rouille / pixels_totaux_feuille) * 100
```

Interprétation :
- `pixels_rouille` = nombre de pixels classés comme rouille
- `pixels_totaux_feuille` = nombre total de pixels appartenant à la feuille
- le résultat est un pourcentage entre `0` et `100`

Si aucune feuille n'est détectée, le code retourne `0.0` pour éviter une division par zéro.

### Étape 3 : calcul de la rugosité

La rugosité mesure la texture de l’image.

Le code :

1. convertit l’image en niveaux de gris
2. applique un léger flou gaussien
3. calcule les gradients Sobel en X et en Y
4. combine les deux gradients pour obtenir une magnitude
5. prend la variance de cette magnitude

Formule simplifiée :

```python
magnitude = sqrt(sobel_x^2 + sobel_y^2)
rugosite = variance(magnitude)
```

Plus la surface est irrégulière, plus la rugosité est élevée.

### Étape 4 : calcul de l’excentricité

L’excentricité décrit la forme générale de la feuille.

Le code :

1. récupère le plus grand contour détecté
2. calcule ses moments
3. en déduit deux valeurs propres `lambda1` et `lambda2`
4. calcule :

```python
excentricite = sqrt(1 - (lambda2 / lambda1))
```

Interprétation :
- proche de `0` : forme plutôt ronde / compacte
- proche de `1` : forme plus allongée

### Étape 5 : normalisation éventuelle

Avant la prédiction, le vecteur peut être transformé par un `StandardScaler` :

```python
X_scaled = scaler.transform(X)
```

Cette étape centre et réduit les valeurs pour éviter qu’une feature domine les autres à cause de son échelle.

### Étape 6 : décision finale du modèle

Il y a 2 cas.

#### Cas A : aucun modèle chargé

Le système utilise une règle simple :

```python
if pct_rouille > 3.0:
  y_pred = 1
else:
  y_pred = 0
```

Donc :
- `0` = saine
- `1` = malade

La confiance est calculée à partir du pourcentage de rouille :

```python
confiance = min(pct_rouille / 10.0, 1.0)
```

ou, si la feuille est jugée saine :

```python
confiance = 1.0 - (pct_rouille / 10.0)
```

#### Cas B : un modèle entraîné est chargé

Le code appelle :

```python
y_pred = modele.predict(X_scaled)[0]
```

Ensuite :
- si c'est un modèle Scikit-Learn, la confiance peut venir de `predict_proba()`
- si c'est un modèle From Scratch, la confiance est estimée par le vote des arbres

### Étape 7 : logique interne de l’arbre From Scratch

Dans `models.py`, l’arbre cherche le meilleur seuil de séparation.

#### Pureté d’un nœud

La fonction `purete_noeud(y)` calcule :

```python
P(t) = max(n0, n1) / N
```

avec :
- `n0` = nombre d’échantillons de classe 0
- `n1` = nombre d’échantillons de classe 1
- `N` = nombre total d’échantillons dans le nœud

#### Qualité d’un split

Pour un seuil donné, le code sépare les données en deux groupes : gauche et droite.

Puis il calcule la pureté pondérée :

```python
P_split = (|G|/N) * P(G) + (|D|/N) * P(D)
```

avec :
- `G` = groupe gauche
- `D` = groupe droit
- `P(G)` = pureté du groupe gauche
- `P(D)` = pureté du groupe droit

Le meilleur split est celui qui maximise cette valeur.

### Résumé ultra simple

Le calcul suit toujours la même logique :

1. lire l’image
2. extraire 3 chiffres
3. éventuellement normaliser ces chiffres
4. envoyer ces chiffres au modèle
5. obtenir `0` ou `1`
6. afficher le diagnostic avec une confiance
