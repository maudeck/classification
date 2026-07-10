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
        Dictionnaire contenant ID_Image, pct_rouille, rugosite,
        densite_taches_centre_bords, label_malade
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
    # X3 : Densité des taches par zone (centre vs bords)
    # =========================================================================
    densite_taches_centre_bords = 0.0
    # On récupère toutes les coordonnées de pixels appartenant à la feuille.
    coords_feuille = np.where(masque_feuille > 0)

    # S'il y a au moins un pixel feuille, on construit les zones centre et bords.
    if coords_feuille[0].size > 0:
        # Boîte englobante minimale de la feuille (xmin, xmax, ymin, ymax).
        y_min, y_max = int(np.min(coords_feuille[0])), int(np.max(coords_feuille[0]))
        x_min, x_max = int(np.min(coords_feuille[1])), int(np.max(coords_feuille[1]))

        h_bbox = y_max - y_min + 1
        w_bbox = x_max - x_min + 1

        if h_bbox > 2 and w_bbox > 2:
            # Marge de 20% : l'intérieur devient la zone centre,
            # le reste de la feuille devient la zone bords.
            marge_y = max(1, int(0.2 * h_bbox))
            marge_x = max(1, int(0.2 * w_bbox))

            masque_centre = np.zeros_like(masque_feuille, dtype=np.uint8)
            masque_centre[y_min + marge_y:y_max - marge_y + 1, x_min + marge_x:x_max - marge_x + 1] = 255

            # Zone centre limitée à la feuille réelle.
            zone_centre = cv2.bitwise_and(masque_centre, masque_feuille)
            # Zone bords = feuille - centre.
            zone_bords = cv2.bitwise_and(cv2.bitwise_not(masque_centre), masque_feuille)

            # Aires utiles (nombre de pixels feuille dans chaque zone).
            aire_centre = float(np.sum(zone_centre > 0))
            aire_bords = float(np.sum(zone_bords > 0))

            # Pixels de rouille présents dans chaque zone.
            rouille_centre = float(np.sum((masque_rouille > 0) & (zone_centre > 0)))
            rouille_bords = float(np.sum((masque_rouille > 0) & (zone_bords > 0)))

            if aire_centre > 0 and aire_bords > 0:
                # Densité = proportion de rouille dans la zone.
                densite_centre = rouille_centre / aire_centre
                densite_bords = rouille_bords / aire_bords
                # Feature finale: ratio centre/bords.
                # > 1 : rouille plus concentrée au centre
                # < 1 : rouille plus concentrée en bordure
                densite_taches_centre_bords = densite_centre / (densite_bords + 1e-10)
    
    return {
        "ID_Image": image_id,
        "pct_rouille": round(pct_rouille, 4),
        "rugosite": round(rugosite, 4),
        "densite_taches_centre_bords": round(densite_taches_centre_bords, 4),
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
        DataFrame avec colonnes : ID_Image, pct_rouille, rugosite,
        densite_taches_centre_bords, label_malade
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
