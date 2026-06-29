"""
models.py
Classes et fonctions pour les modèles "From Scratch" utilisant la métrique Max-Minority.
"""

import numpy as np
from collections import Counter


# =============================================================================
# FONCTIONS UTILITAIRES POUR LA METRIQUE MAX-MINORITY
# =============================================================================

def purete_noeud(y):
    """
    Calcule la pureté d'un nœud selon la métrique Max-Minority.
    P(t) = max_{c in {0,1}} (n_c / N)
    
    Parameters:
    -----------
    y : np.ndarray
        Vecteur des labels du nœud
    
    Returns:
    --------
    float
        Pureté du nœud (entre 0 et 1)
    """
    if len(y) == 0:
        return 0.0
    comptes = np.bincount(y.astype(int))
    return np.max(comptes) / len(y)


def trouver_meilleur_split(X_colonne, y):
    """
    Recherche le seuil optimal pour une colonne en maximisant la Pureté Pondérée.
    P_split = |G|/N * P(G) + |D|/N * P(D)
    
    Parameters:
    -----------
    X_colonne : np.ndarray
        Vecteur des valeurs de la feature
    y : np.ndarray
        Vecteur des labels correspondants
    
    Returns:
    --------
    float or None
        Meilleur seuil trouvé, ou None si pas de split possible
    """
    valeurs_uniques = np.unique(X_colonne)
    if len(valeurs_uniques) <= 1:
        return None
    
    indices_tries = np.argsort(X_colonne)
    X_trie = X_colonne[indices_tries]
    y_trie = y[indices_tries]
    
    meilleur_seuil = None
    meilleure_purete_split = -np.inf
    
    for i in range(1, len(X_trie)):
        if X_trie[i] == X_trie[i - 1]:
            continue
        
        seuil = (X_trie[i] + X_trie[i - 1]) / 2.0
        
        gauche_mask = X_colonne <= seuil
        droite_mask = X_colonne > seuil
        
        y_gauche = y[gauche_mask]
        y_droite = y[droite_mask]
        
        if len(y_gauche) == 0 or len(y_droite) == 0:
            continue
        
        N = len(y)
        P_gauche = purete_noeud(y_gauche)
        P_droite = purete_noeud(y_droite)
        
        purete_split = (len(y_gauche) / N) * P_gauche + (len(y_droite) / N) * P_droite
        
        if purete_split > meilleure_purete_split:
            meilleure_purete_split = purete_split
            meilleur_seuil = seuil
    
    return meilleur_seuil


# =============================================================================
# CLASSE DE NOEUD D'ARBRE DE DECISION
# =============================================================================

class NoeudDecision:
    """
    Noeud d'un arbre de décision Max-Minority.
    """
    def __init__(self, profondeur=0, max_profondeur=None):
        self.profondeur = profondeur
        self.max_profondeur = max_profondeur
        self.indice_feature = None
        self.seuil = None
        self.gauche = None
        self.droite = None
        self.prediction = None
        self.est_feuille = False
    
    def predire(self, X):
        """
        Prédit les labels pour un ensemble d'échantillons.
        
        Parameters:
        -----------
        X : np.ndarray, shape (n_samples, n_features)
        
        Returns:
        --------
        np.ndarray
            Labels prédits
        """
        if self.est_feuille:
            return np.full(X.shape[0], self.prediction)
        
        masque_gauche = X[:, self.indice_feature] <= self.seuil
        masque_droite = ~masque_gauche
        
        predictions = np.zeros(X.shape[0], dtype=int)
        
        if self.gauche is not None:
            predictions[masque_gauche] = self.gauche.predire(X[masque_gauche])
        if self.droite is not None:
            predictions[masque_droite] = self.droite.predire(X[masque_droite])
        
        return predictions


# =============================================================================
# ARBRE DE DECISION MAX-MINORITY (FROM SCRATCH)
# =============================================================================

class MaxMinorityDecisionTree:
    """
    Arbre de décision utilisant la métrique de pureté Max-Minority.
    """
    def __init__(self, max_profondeur=None, min_echantillons_feuille=2):
        self.max_profondeur = max_profondeur
        self.min_echantillons_feuille = min_echantillons_feuille
        self.racine = None
        self.n_features = None
    
    def _construire_arbre(self, X, y, profondeur):
        """
        Construction récursive de l'arbre.
        """
        noeud = NoeudDecision(profondeur=profondeur, max_profondeur=self.max_profondeur)
        
        comptes = np.bincount(y.astype(int))
        label_majoritaire = int(np.argmax(comptes))
        n_total = len(y)
        
        if n_total == 0:
            noeud.est_feuille = True
            noeud.prediction = 0
            return noeud
        
        P_t = purete_noeud(y)
        
        if P_t == 1.0:
            noeud.est_feuille = True
            noeud.prediction = label_majoritaire
            return noeud
        
        if (self.max_profondeur is not None and profondeur >= self.max_profondeur):
            noeud.est_feuille = True
            noeud.prediction = label_majoritaire
            return noeud
        
        if n_total <= self.min_echantillons_feuille:
            noeud.est_feuille = True
            noeud.prediction = label_majoritaire
            return noeud
        
        meilleur_feature_idx = None
        meilleur_seuil = None
        meilleure_purete_split = -np.inf
        
        for idx_feature in range(X.shape[1]):
            X_colonne = X[:, idx_feature]
            seuil = trouver_meilleur_split(X_colonne, y)
            
            if seuil is None:
                continue
            
            masque_gauche = X_colonne <= seuil
            masque_droite = ~masque_gauche
            
            y_gauche = y[masque_gauche]
            y_droite = y[masque_droite]
            
            if len(y_gauche) == 0 or len(y_droite) == 0:
                continue
            
            P_gauche = purete_noeud(y_gauche)
            P_droite = purete_noeud(y_droite)
            purete_split = (len(y_gauche) / n_total) * P_gauche + (len(y_droite) / n_total) * P_droite
            
            if purete_split > meilleure_purete_split:
                meilleure_purete_split = purete_split
                meilleur_feature_idx = idx_feature
                meilleur_seuil = seuil
        
        if meilleur_feature_idx is None:
            noeud.est_feuille = True
            noeud.prediction = label_majoritaire
            return noeud
        
        masque_gauche = X[:, meilleur_feature_idx] <= meilleur_seuil
        masque_droite = ~masque_gauche
        
        noeud.indice_feature = meilleur_feature_idx
        noeud.seuil = meilleur_seuil
        noeud.gauche = self._construire_arbre(X[masque_gauche], y[masque_gauche], profondeur + 1)
        noeud.droite = self._construire_arbre(X[masque_droite], y[masque_droite], profondeur + 1)
        
        return noeud
    
    def fit(self, X, y):
        """
        Entraîne l'arbre de décision.
        
        Parameters:
        -----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        """
        self.n_features = X.shape[1]
        self.racine = self._construire_arbre(X, y, profondeur=0)
        return self
    
    def predict(self, X):
        """
        Prédit les labels pour un ensemble d'échantillons.
        
        Parameters:
        -----------
        X : np.ndarray, shape (n_samples, n_features)
        
        Returns:
        --------
        np.ndarray, shape (n_samples,)
        """
        return self.racine.predire(X)


# =============================================================================
# FORET ALEATOIRE MAX-MINORITY (FROM SCRATCH)
# =============================================================================

class MaxMinorityRandomForest:
    """
    Forêt aléatoire utilisant la métrique Max-Minority avec Bagging.
    """
    def __init__(self, n_arbres=10, max_profondeur=None, min_echantillons_feuille=2):
        self.n_arbres = n_arbres
        self.max_profondeur = max_profondeur
        self.min_echantillons_feuille = min_echantillons_feuille
        self.arbres = []
    
    def fit(self, X, y):
        """
        Entraîne la forêt aléatoire avec Bagging.
        
        Parameters:
        -----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        """
        n_samples = X.shape[0]
        self.arbres = []
        
        for i in range(self.n_arbres):
            indices_bootstrap = np.random.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[indices_bootstrap]
            y_boot = y[indices_bootstrap]
            
            arbre = MaxMinorityDecisionTree(
                max_profondeur=self.max_profondeur,
                min_echantillons_feuille=self.min_echantillons_feuille
            )
            arbre.fit(X_boot, y_boot)
            self.arbres.append(arbre)
        
        return self
    
    def predict(self, X):
        """
        Prédit par vote majoritaire de tous les arbres.
        
        Parameters:
        -----------
        X : np.ndarray, shape (n_samples, n_features)
        
        Returns:
        --------
        np.ndarray, shape (n_samples,)
        """
        predictions_arbres = np.array([arbre.predict(X) for arbre in self.arbres])
        votes = np.apply_along_axis(lambda x: Counter(x).most_common(1)[0][0], 0, predictions_arbres)
        return votes.astype(int)
