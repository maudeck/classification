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

# CSS simple et propre pour l'interface
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #f7f8fa 0%, #ffffff 100%);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    h1, h2, h3 {
        color: #1f2937;
        font-weight: 700;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }

    .stImage {
        border-radius: 12px;
    }

    .galerie-image {
        border-radius: 12px;
        border: 1px solid #e5e7eb;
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

    .simple-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 6px 24px rgba(15, 23, 42, 0.05);
    }

    .simple-divider {
        border-top: 1px solid #e5e7eb;
        margin: 1rem 0;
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

    modele, scaler, type_modele = charger_modele_et_scaler()

    with st.sidebar:

        if modele is None:
            st.warning("Aucun modèle trouvé")
        else:
            st.success(f"Modèle : {type_modele}")

        st.markdown("### Upload")
        uploaded_file = st.file_uploader(
            "Image de feuille de maïs",
            type=["png", "jpg", "jpeg"],
            help="Choisis une photo de feuille de maïs",
            key="diagnostic_uploader"
        )

        st.markdown("---")
        st.markdown("### Infos")
        st.write("- Les photos s'affichent à droite")
        st.write("- Le diagnostic se lance automatiquement après upload")
        st.write("- Si aucun modèle n'est chargé, un seuil simple est utilisé")

    col_main_left, col_main_right = st.columns([1.1, 1.6], gap="large")

    with col_main_left:
        st.markdown('<div class="simple-card">', unsafe_allow_html=True)
        st.subheader("Résultat")

        if uploaded_file is None:
            st.info("Uploade une image dans le sidebar pour lancer l'analyse.")
        else:
            image_pil = Image.open(uploaded_file)
            st.image(image_pil, caption=uploaded_file.name, use_container_width=True)

            chemin_sauvegarde = sauvegarder_image(uploaded_file)

            with st.spinner("Analyse en cours..."):
                time.sleep(0.5)
                resultat = diagnostiquer_image(chemin_sauvegarde, modele, scaler, type_modele)

            if "erreur" in resultat:
                st.error(f"Erreur lors de l'analyse : {resultat['erreur']}")
            else:
                if resultat["prediction"] == 1:
                    st.error(f"🔴 {resultat['diagnostic']}")
                else:
                    st.success(f"🟢 {resultat['diagnostic']}")

                confiance_display = resultat["confiance"] if resultat["confiance"] is not None else 0.0
                st.markdown(f"**Confiance :** {confiance_display:.2%}")
                st.markdown(f"**Modèle :** {resultat['type_modele']}")
                st.markdown("---")
                st.markdown("**Caractéristiques extraites**")
                st.write(f"- Pourcentage de rouille (X₁) : **{resultat['pct_rouille']:.2f}%**")
                st.write(f"- Rugosité (X₂) : **{resultat['rugosite']:.4f}**")
                st.write(f"- Excentricité (X₃) : **{resultat['excentricite']:.4f}**")
                auto_label = "Malade" if resultat["prediction"] == 1 else "Saine"
                st.caption(f"Diagnostic effectué le {resultat['timestamp']} | Label auto : {auto_label}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_main_right:
        st.markdown('<div class="simple-card">', unsafe_allow_html=True)
        st.subheader("Galerie d'historique")

        dossier_uploads = "uploads"
        if os.path.exists(dossier_uploads):
            fichiers_images = sorted(
                [f for f in os.listdir(dossier_uploads)
                 if Path(f).suffix.lower() in {".png", ".jpg", ".jpeg"}],
                reverse=True
            )

            if fichiers_images:
                st.caption(f"{len(fichiers_images)} image(s) analysée(s) au total.")

                n_colonnes = 2
                for i in range(0, len(fichiers_images), n_colonnes):
                    cols = st.columns(n_colonnes)
                    for j, nom_fichier in enumerate(fichiers_images[i:i + n_colonnes]):
                        chemin = os.path.join(dossier_uploads, nom_fichier)

                        with cols[j]:
                            try:
                                img = Image.open(chemin)
                                st.image(img, use_container_width=True)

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
                st.info("Aucune image analysée pour le moment. Uploade une image dans le sidebar.")
        else:
            st.info("Le dossier d'historique n'existe pas encore.")
        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
