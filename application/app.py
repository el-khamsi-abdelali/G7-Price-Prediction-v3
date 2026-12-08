
import streamlit as st
import numpy as np
import joblib

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Immobilière",
    page_icon="🏠",
    layout="centered"
)

# Chargement du modèle et du scaler
model = joblib.load("application/model/model.pkl")
scaler = joblib.load("application/model/scaler.pkl")

# Titre
st.title("🏠 Prédiction des prix immobiliers")
st.write("Application basée sur un Neural Network (MLPRegressor)")
st.caption("Développé par : EL KHAMSI ABDELALI  | Projet G7 - 2026")
st.caption("Encadré par  :  ayoub aoulalay ")

st.divider()

# Informations du logement
st.header("Informations du logement")

MedInc = st.number_input("Revenu moyen", min_value=0.0, value=3.0)
HouseAge = st.number_input("Âge moyen des maisons", min_value=0.0, value=20.0)
AveRooms = st.number_input("Nombre moyen de chambres", min_value=0.0, value=5.0)
AveBedrms = st.number_input("Nombre moyen de chambres à coucher", min_value=0.0, value=1.0)
Population = st.number_input("Population", min_value=0.0, value=1000.0)
AveOccup = st.number_input("Nombre moyen d'occupants", min_value=0.0, value=3.0)
st.subheader("Localisation du logement")

st.info(
    "Ouvrez Google Maps, recherchez le logement, "
    "puis copiez ses coordonnées GPS."
)

Latitude = st.number_input(
    "Latitude",
    min_value=32.0,
    max_value=42.0,
    value=35.0,
    format="%.6f"
)

Longitude = st.number_input(
    "Longitude",
    min_value=-125.0,
    max_value=-114.0,
    value=-119.0,
    format="%.6f"
)

st.link_button(
    "Ouvrir Google Maps",
    "https://maps.google.com/"
)

st.divider()

# Bouton de prédiction
if st.button("Prédire le prix", type="primary"):

    # Préparation des données
    input_data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    # Standardisation
    input_scaled = scaler.transform(input_data)

    # Prédiction
    prediction = model.predict(input_scaled)

    # Conversion en dollars
    prix = prediction[0] * 100000

    # Affichage du résultat
    st.success("Prédiction effectuée avec succès !")

    st.subheader("Prix estimé du logement")

    st.metric(
        label="Prix estimé",
        value=f"${prix:,.2f}"
    )

    st.caption("Estimation basée sur le dataset California Housing.")
    st.caption("Développé par : EL KHAMSI ABDELALI | Projet G7 - 2026")
    st.caption("Encadré par  :  ayoub aoulalay")
