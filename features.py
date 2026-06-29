"""
features.py
Module d'extraction des caractéristiques pour le diagnostic de la Rouille Polysora.
"""

import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path


def extraire_caracteristiques(image_path, label_malade):
    """
    Extrait les caractéristiques d'une image de feuille de maïs.
    
    Parameters:
    -----------
    image_path : str
        Chemin vers le fichier image
    label_malade : int
        0 pour feuille saine, 1 pour feuille malade
    
    Returns:
    --------
    dict
        Dictionnaire contenant ID_Image, pct_rouille, rugosite, excentricite, label_malade
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")
    
    image_id = Path(image_path).stem
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # =========================================================================
    # X1 : Pourcentage de rouille (pct_rouille)
    # =========================================================================
    masque_rouille = cv2.inRange(image_hsv, (10, 50, 50), (30, 255, 255))
    masque_rouille += cv2.inRange(image_hsv, (25, 40, 40), (35, 255, 200))
    
    masque_vert = cv2.inRange(image_hsv, (35, 40, 40), (85, 255, 255))
    masque_feuille = cv2.bitwise_or(masque_vert, masque_rouille)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masque_feuille = cv2.morphologyEx(masque_feuille, cv2.MORPH_CLOSE, kernel)
    masque_feuille = cv2.morphologyEx(masque_feuille, cv2.MORPH_OPEN, kernel)
    
    pixels_rouille = np.sum(masque_rouille > 0)
    pixels_totaux_feuille = np.sum(masque_feuille > 0)
    
    if pixels_totaux_feuille == 0:
        pct_rouille = 0.0
    else:
        pct_rouille = (pixels_rouille / pixels_totaux_feuille) * 100.0
    
    # =========================================================================
    # X2 : Rugosité (Rugosite)
    # =========================================================================
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    
    sobel_x = cv2.Sobel(gris, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gris, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    rugosite = float(np.var(magnitude))
    
    # =========================================================================
    # X3 : Excentricité (contours de la feuille)
    # =========================================================================
    contours, _ = cv2.findContours(masque_feuille, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    excentricite = 0.0
    if contours:
        plus_grand_contour = max(contours, key=cv2.contourArea)
        aire = cv2.contourArea(plus_grand_contour)
        
        if aire > 100:
            M = cv2.moments(plus_grand_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                mu20 = M["mu20"] / M["m00"]
                mu02 = M["mu02"] / M["m00"]
                mu11 = M["mu11"] / M["m00"]
                
                lambda1 = 0.5 * (mu20 + mu02 + np.sqrt((mu20 - mu02)**2 + 4 * mu11**2))
                lambda2 = 0.5 * (mu20 + mu02 - np.sqrt((mu20 - mu02)**2 + 4 * mu11**2))
                
                if lambda2 > 1e-10:
                    excentricite = float(np.sqrt(1 - (lambda2 / lambda1)))
                else:
                    excentricite = 0.0
    
    return {
        "ID_Image": image_id,
        "pct_rouille": round(pct_rouille, 4),
        "rugosite": round(rugosite, 4),
        "excentricite": round(excentricite, 4),
        "label_malade": label_malade
    }


def parcourir_dataset(dossier_dataset="dataset"):
    """
    Parcourt les dossiers saines/ et malades/ et extrait un DataFrame.
    
    Parameters:
    -----------
    dossier_dataset : str
        Chemin racine du dataset
    
    Returns:
    --------
    pd.DataFrame
        DataFrame avec colonnes : ID_Image, pct_rouille, rugosite, excentricite, label_malade
    """
    dossiers = {
        0: os.path.join(dossier_dataset, "saines"),
        1: os.path.join(dossier_dataset, "malades")
    }
    
    resultats = []
    
    for label, dossier in dossiers.items():
        if not os.path.exists(dossier):
            print(f"ATTENTION : Le dossier '{dossier}' n'existe pas.")
            continue
        
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
        fichiers = [f for f in os.listdir(dossier) 
                    if os.path.isfile(os.path.join(dossier, f)) 
                    and Path(f).suffix.lower() in extensions]
        
        print(f"Traitement de {len(fichiers)} images dans '{dossier}' (label={label})...")
        
        for fichier in fichiers:
            chemin_image = os.path.join(dossier, fichier)
            try:
                caracteristiques = extraire_caracteristiques(chemin_image, label)
                resultats.append(caracteristiques)
            except Exception as e:
                print(f"Erreur lors du traitement de {fichier} : {e}")
    
    df = pd.DataFrame(resultats)
    return df


if __name__ == "__main__":
    df = parcourir_dataset("dataset")
    print(f"\nDataFrame final : {len(df)} images traitées.")
    print(df.head())
    print(f"\nRépartition des classes :\n{df['label_malade'].value_counts()}")
    
    df.to_csv("caracteristiques_feuilles.csv", index=False)
    print("\nFichier sauvegardé : caracteristiques_feuilles.csv")
