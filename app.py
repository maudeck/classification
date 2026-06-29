"""
app.py
Application Web Streamlit pour le diagnostic de la Rouille Polysora sur feuilles de maïs.
"""

import os
import cv2
import numpy as np
import pandas as pd
import pickle
import time
from pathlib import Path
from datetime import datetime

import streamlit as st
from PIL import Image

from features import extraire_caracteristiques
from models import MaxMinorityDecisionTree, MaxMinorityRandomForest


# =============================================================================
# CONFIGURATION DE LA PAGE
# =============================================================================

st.set_page_config(
    page_title="Diagnostic Rouille Polysora - Maïs",
    page_icon="🌽",
    layout="wide"
)

# CSS pour la galerie
st.markdown("""
<style>
    .galerie-image {
        border-radius: 10px;
        border: 2px solid #ddd;
        transition: transform 0.2s;
    }
    .galerie-image:hover {
        transform: scale(1.05);
        border-color: #4CAF50;
    }
    .diagnostic-sain {
        color: #2E7D32;
        font-weight: bold;
        font-size: 14px;
    }
    .diagnostic-malade {
        color: #C62828;
        font-weight: bold;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

@st.cache_resource
def charger_modele_et_scaler():
    """
    Charge le modèle et le scaler depuis les fichiers pickle.
    Cherche d'abord le modèle Scikit-Learn, sinon le modèle From Scratch.
    
    Returns:
    --------
    tuple
        (modele, scaler, type_modele)
    """
    scaler_path = "scaler.pkl"
    
    modele_sklearn_path = "meilleur_modele.pkl"
    modele_scratch_path = "meilleur_modele_from_scratch.pkl"
    
    scaler = None
    modele = None
    type_modele = None
    
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    
    if os.path.exists(modele_sklearn_path):
        with open(modele_sklearn_path, "rb") as f:
            modele = pickle.load(f)
        type_modele = "Scikit-Learn"
    elif os.path.exists(modele_scratch_path):
        with open(modele_scratch_path, "rb") as f:
            modele = pickle.load(f)
        type_modele = "From Scratch"
    else:
        return None, None, None
    
    return modele, scaler, type_modele


def sauvegarder_image(uploaded_file, dossier_uploads="uploads"):
    """
    Sauvegarde une image uploadée dans le dossier uploads/.
    
    Parameters:
    -----------
    uploaded_file : UploadedFile
        Fichier uploadé via st.file_uploader
    dossier_uploads : str
        Dossier de destination
    
    Returns:
    --------
    str
        Chemin de l'image sauvegardée
    """
    os.makedirs(dossier_uploads, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    extension = Path(uploaded_file.name).suffix
    nom_fichier = f"{timestamp}{extension}"
    chemin_complet = os.path.join(dossier_uploads, nom_fichier)
    
    with open(chemin_complet, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return chemin_complet


def diagnostiquer_image(image_path, modele, scaler, type_modele):
    """
    Diagnostique une image de feuille de maïs.
    
    Parameters:
    -----------
    image_path : str
        Chemin de l'image
    modele : objet
        Modèle chargé (From Scratch ou Scikit-Learn) ou None
    scaler : StandardScaler or None
        Scaler pour normaliser les features
    type_modele : str
        "Scikit-Learn" ou "From Scratch" ou None
    
    Returns:
    --------
    dict
        Résultats du diagnostic
    """
    try:
        label_temp = 0
        caracteristiques = extraire_caracteristiques(image_path, label_temp)
        
        X = np.array([[
            caracteristiques["pct_rouille"],
            caracteristiques["rugosite"],
            caracteristiques["excentricite"]
        ]])
        
        if scaler is not None:
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        if modele is not None:
            if type_modele == "From Scratch":
                y_pred = int(modele.predict(X_scaled)[0])
                if hasattr(modele, 'arbres') and modele.arbres:
                    predictions_individuelles = [int(arbre.predict(X_scaled)[0]) for arbre in modele.arbres]
                else:
                    predictions_individuelles = [y_pred]
                confiance = sum(predictions_individuelles) / len(predictions_individuelles)
            else:
                y_pred = int(modele.predict(X_scaled)[0])
                if hasattr(modele, 'predict_proba'):
                    probas = modele.predict_proba(X_scaled)[0]
                    confiance = float(probas[y_pred])
                else:
                    confiance = 1.0
        else:
            pct_rouille = caracteristiques["pct_rouille"]
            if pct_rouille > 3.0:
                y_pred = 1
                confiance = min(pct_rouille / 10.0, 1.0)
            else:
                y_pred = 0
                confiance = 1.0 - (pct_rouille / 10.0)
            confiance = max(confiance, 0.5)
        
        label_diagnostic = "Malade (Rouille Polysora détectée)" if y_pred == 1 else "Saine (Pas de rouille détectée)"
        
        return {
            "pct_rouille": caracteristiques["pct_rouille"],
            "rugosite": caracteristiques["rugosite"],
            "excentricite": caracteristiques["excentricite"],
            "prediction": y_pred,
            "diagnostic": label_diagnostic,
            "confiance": confiance,
            "type_modele": type_modele if type_modele else "Auto (seuil sur pct_rouille)",
            "chemin_image": image_path,
            "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        }
    except Exception as e:
        return {
            "erreur": str(e),
            "chemin_image": image_path,
            "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        }


# =============================================================================
# INTERFACE PRINCIPALE
# =============================================================================

def main():
    """
    Interface Streamlit principale.
    """
    st.title("🌽 Diagnostic de la Rouille Polysora sur Maïs")
    st.markdown("---")
    
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Type de culture", "Maïs", delta=None)
    with col_info2:
        st.metric("Maladie ciblée", "Rouille Polysora", delta=None)
    with col_info3:
        st.metric("Localisation", "Madagascar", delta=None)
    
    st.markdown("---")
    
    modele, scaler, type_modele = charger_modele_et_scaler()
    
    if modele is None:
        st.warning("Aucun modèle entraîné trouvé. L'application utilise un diagnostic automatique basé sur le pourcentage de rouille.")
    else:
        st.success(f"Modèle chargé avec succès ({type_modele})")
    
    # =========================================================================
    # SECTION 1 : UPLOAD ET DIAGNOSTIC AUTOMATIQUE
    # =========================================================================
    st.header("📤 Upload et Diagnostic d'Image")
    
    col_info, col_upload = st.columns([2, 1])
    with col_info:
        st.info("Uploadez une feuille de maïs : le code détermine automatiquement si elle est saine ou malade.")
    with col_upload:
        uploaded_file = st.file_uploader(
            "Image de feuille de maïs",
            type=["png", "jpg", "jpeg"],
            help="Sélectionnez une photo de feuille de maïs",
            key="diagnostic_uploader"
        )
    
    if uploaded_file is not None:
        col_img, col_result = st.columns([1, 1])
        
        image_pil = Image.open(uploaded_file)
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        
        with col_img:
            st.subheader("Image chargée")
            st.image(image_pil, caption=uploaded_file.name, use_column_width=True)
        
        chemin_sauvegarde = sauvegarder_image(uploaded_file)
        
        with st.spinner("Analyse en cours..."):
            time.sleep(0.5)
            resultat = diagnostiquer_image(chemin_sauvegarde, modele, scaler, type_modele)
        
        with col_result:
            st.subheader("Résultat du Diagnostic")
            
            if "erreur" in resultat:
                st.error(f"Erreur lors de l'analyse : {resultat['erreur']}")
            else:
                if resultat["prediction"] == 1:
                    st.error(f"🔴 **{resultat['diagnostic']}**")
                else:
                    st.success(f"🟢 **{resultat['diagnostic']}**")
                
                confiance_display = resultat["confiance"] if resultat["confiance"] is not None else 0.0
                st.markdown(f"**Confiance :** {confiance_display:.2%}")
                st.markdown(f"**Modèle :** {resultat['type_modele']}")
                
                st.markdown("---")
                st.markdown("**Caractéristiques extraites :**")
                st.write(f"- Pourcentage de rouille (X₁) : **{resultat['pct_rouille']:.2f}%**")
                st.write(f"- Rugosité (X₂) : **{resultat['rugosite']:.4f}**")
                st.write(f"- Excentricité (X₃) : **{resultat['excentricite']:.4f}**")
                
                auto_label = "Malade" if resultat["prediction"] == 1 else "Saine"
                st.markdown(f"*Diagnostic effectué le {resultat['timestamp']} | Label auto : {auto_label}*")
    
    # =========================================================================
    # SECTION 2 : GALERIE D'HISTORIQUE
    # =========================================================================
    st.markdown("---")
    st.header("📸 Galerie d'Historique des Analyses")
    
    dossier_uploads = "uploads"
    if os.path.exists(dossier_uploads):
        fichiers_images = sorted(
            [f for f in os.listdir(dossier_uploads)
             if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg"}],
            reverse=True
        )
        
        if fichiers_images:
            st.markdown(f"**{len(fichiers_images)} image(s) analysée(s) au total.**")
            
            n_colonnes = 4
            for i in range(0, len(fichiers_images), n_colonnes):
                cols = st.columns(n_colonnes)
                for j, nom_fichier in enumerate(fichiers_images[i:i + n_colonnes]):
                    chemin = os.path.join(dossier_uploads, nom_fichier)
                    
                    with cols[j]:
                        try:
                            img = Image.open(chemin)
                            st.image(img, use_column_width=True)
                            
                            resultat = diagnostiquer_image(chemin, modele, scaler, type_modele)
                            
                            if "erreur" not in resultat:
                                if resultat["prediction"] == 1:
                                    st.markdown(
                                        f"<p class='diagnostic-malade'>🔴 {resultat['diagnostic']}</p>",
                                        unsafe_allow_html=True
                                    )
                                else:
                                    st.markdown(
                                        f"<p class='diagnostic-sain'>🟢 {resultat['diagnostic']}</p>",
                                        unsafe_allow_html=True
                                    )
                                st.caption(f"{resultat['timestamp']}")
                            else:
                                st.caption("Erreur d'analyse")
                        except Exception as e:
                            st.caption(f"Erreur : {e}")
        else:
            st.info("Aucune image analysée pour le moment. Uploadez une image ci-dessus.")
    else:
        st.info("Le dossier d'historique n'existe pas encore. Uploadez une image pour commencer.")


if __name__ == "__main__":
    main()
