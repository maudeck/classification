# Guide oral - Questions possibles sur le projet de classification

Ce document sert de fiche de révision pour expliquer le code au professeur.
L'idée principale du projet est de diagnostiquer la Rouille Polysora sur des feuilles de maïs à partir d'images.

## 1. Résumé du projet

Le projet suit une chaîne simple :

1. L'utilisateur charge une image de feuille de maïs.
2. Le programme extrait 3 caractéristiques visuelles.
3. Un modèle décide si la feuille est saine ou malade.
4. Le résultat est affiché dans l'application Streamlit.

Les 3 caractéristiques utilisées sont :

- `pct_rouille` : pourcentage de zones suspectes de rouille.
- `rugosite` : mesure de texture / irrégularité.
- `excentricite` : forme générale du contour de la feuille.

---

## 2. Bibliothèques utilisées et pourquoi

### `streamlit`

Utilisé pour créer l'interface web.

Pourquoi :

- permet de faire une application interactive rapidement,
- gère l'upload d'images,
- affiche les résultats, métriques et galerie d'historique.

### `opencv-python` (`cv2`)

Utilisé pour tout ce qui concerne le traitement d'image.

Pourquoi :

- lire les images depuis le disque,
- convertir les espaces de couleur,
- créer des masques de couleur,
- détecter les contours,
- calculer les gradients et la texture,
- appliquer des opérations morphologiques.

### `numpy`

Utilisé pour manipuler les tableaux de données et faire les calculs numériques.

Pourquoi :

- stockage des features sous forme de vecteurs,
- calcul de moyennes, variances et seuils,
- opérations sur les matrices utilisées par les modèles.

### `pandas`

Utilisé pour travailler avec les données du dataset et les résultats.

Pourquoi :

- charger / sauvegarder le CSV des caractéristiques,
- organiser les données d'entraînement,
- comparer les performances des modèles.

### `scikit-learn`

Utilisé pour la partie comparaison avec des modèles classiques.

Pourquoi :

- `train_test_split` pour séparer entraînement / test,
- `StandardScaler` pour normaliser les features,
- `DecisionTreeClassifier` et `RandomForestClassifier` pour avoir une référence standard,
- métriques `accuracy`, `precision`, `recall`.

### `Pillow` (`PIL`)

Utilisé pour ouvrir les images uploadées dans Streamlit.

Pourquoi :

- lire les fichiers image envoyés par l'utilisateur,
- les afficher dans l'interface,
- les convertir ensuite en tableau pour OpenCV.

### `pickle`

Utilisé pour sauvegarder et recharger le modèle entraîné et le scaler.

Pourquoi :

- éviter de réentraîner à chaque lancement,
- garder le meilleur modèle trouvé,
- relancer l'application directement avec un modèle prêt.

### Modules standards Python

- `os` : gestion des dossiers et chemins.
- `pathlib.Path` : manipulation plus propre des extensions et noms de fichiers.
- `datetime` et `time` : horodatage et petit délai d'affichage.
- `collections.Counter` : vote majoritaire dans la forêt from scratch.

---

## 3. Comment la fonction image fonctionne

La logique principale se trouve dans l'extraction de caractéristiques.

### Étape 1 : lecture de l'image

Le code lit l'image avec OpenCV.

- si l'image est invalide, il affiche une erreur,
- sinon il continue vers l'analyse.

### Étape 2 : conversion en HSV

L'image est convertie en espace HSV.

Pourquoi HSV :

- l'information de couleur est plus facile à segmenter que dans RGB,
- on peut mieux isoler le vert de la feuille et les zones brun-orangé de la rouille.

### Étape 3 : calcul du pourcentage de rouille

Le code crée des masques couleur :

- un masque pour les pixels qui ressemblent à la rouille,
- un masque pour les pixels verts de la feuille.

Ensuite :

- les masques sont nettoyés avec des opérations morphologiques,
- on compte les pixels rouillés,
- on divise par le nombre total de pixels de feuille,
- on obtient `pct_rouille` en pourcentage.

### Étape 4 : calcul de la rugosité

Le code :

- convertit l'image en niveau de gris,
- applique un flou léger,
- calcule les gradients horizontaux et verticaux avec Sobel,
- mesure l'énergie / variance des contours,
- transforme cela en indicateur de rugosité.

Idée à dire à l'oral :

- plus l'image est texturée et irrégulière, plus la variance des gradients est forte.

### Étape 5 : calcul de l'excentricité

Le code cherche le plus grand contour de la feuille.

Ensuite il calcule les moments du contour pour estimer sa forme.

L'excentricité sert à mesurer si la feuille est plutôt allongée ou non.

### Étape 6 : prédiction

Une fois les 3 features extraites, le système envoie le vecteur au modèle.

Si aucun modèle n'est chargé, le code utilise une règle simple :

- si `pct_rouille > 3%` alors feuille malade,
- sinon feuille saine.

---

## 4. Algorithmes utilisés

### A. Segmenter l'image par couleur

C'est la première idée algorithmique.

On utilise des seuils dans l'espace HSV pour détecter :

- le vert de la feuille,
- les tons suspects de rouille.

Pourquoi ce choix :

- simple,
- rapide,
- adapté à un projet scolaire,
- facile à expliquer à l'oral.

### B. Nettoyage morphologique

Les opérations `close` et `open` servent à enlever le bruit.

Pourquoi :

- supprimer les petits trous,
- supprimer les petites taches isolées,
- obtenir une segmentation plus propre.

### C. Extraction de texture par gradients Sobel

Le filtre Sobel mesure les variations d'intensité.

Pourquoi :

- une feuille malade peut avoir une texture plus irrégulière,
- la rouille crée souvent plus de détails locaux.

### D. Calcul d'excentricité à partir des moments

Les moments géométriques servent à décrire la forme de l'objet.

Pourquoi :

- on veut résumer la silhouette de la feuille avec un chiffre,
- l'excentricité dit si la forme est plus ou moins allongée.

### E. Arbre de décision from scratch

Le code implémente un arbre de décision maison avec une métrique appelée Max-Minority.

Principe :

- à chaque nœud, le code cherche le meilleur seuil de séparation,
- il choisit le split qui maximise la pureté pondérée,
- il s'arrête si le nœud est pur, trop petit, ou trop profond.

### F. Forêt aléatoire from scratch

Le code construit plusieurs arbres sur des échantillons bootstrap.

Ensuite :

- chaque arbre vote,
- la classe finale est celle qui a le plus de votes.

Pourquoi :

- plus robuste qu'un seul arbre,
- réduit la variance,
- souvent plus stable sur des données bruitées.

### G. Modèles Scikit-Learn

Le projet compare aussi ses modèles maison avec :

- `DecisionTreeClassifier`,
- `RandomForestClassifier`.

Pourquoi :

- avoir une référence standard,
- vérifier si les modèles from scratch sont cohérents,
- comparer les performances.

---

## 5. Questions probables du professeur et réponses courtes

### Pourquoi avoir choisi Python ?

Parce qu'il est très utilisé en intelligence artificielle et en traitement d'image, et qu'il existe beaucoup de bibliothèques adaptées.

### Pourquoi OpenCV ?

Parce que c'est la bibliothèque la plus pratique pour lire, transformer et analyser des images.

### Pourquoi Streamlit ?

Parce qu'on peut créer rapidement une interface web simple pour tester le modèle sans construire un front-end complexe.

### Pourquoi utiliser HSV au lieu de RGB ?

HSV sépare mieux la couleur de la luminosité, donc la segmentation de la rouille et du vert est plus facile.

### Pourquoi extraire seulement 3 caractéristiques ?

Parce que le projet est basé sur une approche simple et explicable, et que ces 3 variables résument déjà bien l'image.

### Pourquoi ne pas utiliser un réseau de neurones ?

Parce que le dataset semble limité et qu'on veut un modèle plus simple à expliquer à l'oral.

### Pourquoi un arbre de décision ?

Parce qu'il est facile à interpréter et permet de comprendre les critères de séparation.

### Pourquoi une forêt aléatoire ?

Parce qu'elle combine plusieurs arbres et généralise souvent mieux qu'un seul arbre.

### Pourquoi normaliser les données avec `StandardScaler` ?

Pour mettre les features sur une échelle comparable et aider certains modèles à mieux fonctionner.

### Pourquoi sauvegarder le modèle en pickle ?

Pour réutiliser directement le modèle entraîné sans tout recalculer à chaque lancement.

### Que se passe-t-il si le modèle n'existe pas ?

Le programme utilise une règle de secours basée sur le pourcentage de rouille.

### Comment sait-on qu'une feuille est malade ?

Le code compare les couleurs et la texture de l'image, puis le modèle décide à partir des caractéristiques extraites.

### Quel est le rôle de la rugosité ?

Elle capture l'irrégularité de texture, ce qui peut aider à distinguer une feuille saine d'une feuille atteinte.

### Quel est le rôle de l'excentricité ?

Elle décrit la forme globale de la feuille et peut aider à repérer des contours anormaux.

### Pourquoi le seuil de 3% ?

Parce que c'est une règle simple de décision de secours, utile quand aucun modèle n'est chargé.

### Quelle est la différence entre précision et rappel ?

- La précision mesure la proportion de bonnes prédictions parmi les cas annoncés comme malades.
- Le rappel mesure la capacité à retrouver les vraies feuilles malades.

### Qu'est-ce que le bagging ?

C'est une méthode qui entraîne plusieurs modèles sur des échantillons différents, puis combine leurs décisions.

### Pourquoi utiliser plusieurs modèles dans le script d'entraînement ?

Pour comparer une approche maison avec des modèles Scikit-Learn et garder le meilleur.

---

## 6. Explication simple à donner à l'oral

Tu peux dire quelque chose comme :

> On a utilisé OpenCV pour traiter les images, NumPy pour les calculs, Streamlit pour l'interface et Scikit-Learn pour comparer nos modèles avec des références classiques. L'image est d'abord segmentée en HSV pour détecter la rouille et la feuille, puis on extrait trois caractéristiques : pourcentage de rouille, rugosité et excentricité. Ensuite on entraîne un arbre de décision et une forêt aléatoire, y compris une version from scratch, pour classer la feuille en saine ou malade.

---

## 7. Si le professeur demande "pourquoi cette méthode ?"

Réponse courte :

- parce qu'elle est simple à expliquer,
- parce qu'elle fonctionne avec peu de caractéristiques,
- parce qu'elle est rapide à exécuter,
- parce qu'elle est adaptée à un projet de classification d'images à petite échelle.

---

## 8. Limites possibles à reconnaître

Si le professeur te pousse un peu, tu peux dire honnêtement que :

- la segmentation par couleur dépend de la luminosité et de la qualité des photos,
- les seuils HSV peuvent être sensibles aux variations de caméra,
- 3 caractéristiques restent une approche simple, donc moins puissante qu'un modèle profond,
- le projet est plus interprétable qu'un réseau de neurones, mais potentiellement moins performant sur un gros dataset.

---

## 9. Les mots-clés à retenir

- traitement d'image,
- segmentation HSV,
- masques binaires,
- opérations morphologiques,
- gradients Sobel,
- moments géométriques,
- arbre de décision,
- forêt aléatoire,
- bootstrap,
- vote majoritaire,
- StandardScaler,
- précision / rappel,
- interprétabilité.
