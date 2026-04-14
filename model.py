# app.py
import streamlit as st
import pickle

# -----------------------------
# Load Model & Encoders
# -----------------------------

model = pickle.load(open("cricket_model.pkl", "rb"))

team1_encoder = pickle.load(open("team1_encoder.pkl", "rb"))
team2_encoder = pickle.load(open("team2_encoder.pkl", "rb"))
winner_encoder = pickle.load(open("winner_encoder.pkl", "rb"))

# -----------------------------
# Prediction Function
# -----------------------------

def predict_winner(team1, team2):
    team1_encoded = team1_encoder.transform([team1])[0]
    team2_encoded = team2_encoder.transform([team2])[0]

    prediction = model.predict([[team1_encoded, team2_encoded]])[0]

    winner = winner_encoder.inverse_transform([prediction])[0]
    return winner

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🏏 Cricket Match Winner Prediction")

st.write("Select teams to predict match winner")

# Dropdowns
team1 = st.selectbox("Select Team 1", team1_encoder.classes_)
team2 = st.selectbox("Select Team 2", team2_encoder.classes_)

# Button
if st.button("Predict Winner"):

    if team1 == team2:
        st.error("❌ Both teams cannot be same!")
    else:
        result = predict_winner(team1, team2)
        st.success(f"🏆 Predicted Winner: {result}")