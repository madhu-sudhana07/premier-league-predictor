import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb  # Make sure this is imported
import datetime
# You can remove 'import joblib' completely as we no longer need it

@st.cache_resource
def load_assets():
    # 1. Initialize an empty XGBoost classifier
    model = xgb.XGBClassifier()
    
    # 2. Load the native JSON model (DO NOT use joblib here)
    model.load_model('xgboost_pl_model.json')
    
    # 3. Load the historical data
    df = pd.read_csv('master_historical_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    return model, df

clf, df_master = load_assets()

# Extract a list of all unique teams
all_teams = sorted(list(set(df_master['HomeTeam'].tolist() + df_master['AwayTeam'].tolist())))

# 2. Build the Web UI
st.title("🏆 Premier League Match Predictor")
st.markdown("Predict upcoming fixtures using an XGBoost model trained on 6 years of match data.")

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("Home Team", all_teams, index=all_teams.index("Arsenal"))
with col2:
    away_team = st.selectbox("Away Team", all_teams, index=all_teams.index("Man United"))

match_date = st.date_input("Match Date", datetime.date.today() + datetime.timedelta(days=1))

# 3. Prediction Logic
if st.button("Predict Match"):
    if home_team == away_team:
        st.error("Home and Away teams cannot be the same!")
    else:
        # (Insert the get_latest_stats() function here from the Colab script)
        # ...
        
        # Format the output using Streamlit metrics
        st.subheader(f"Prediction: {home_team} vs {away_team}")
        
        # Example probability outputs (replace with actual inference variables)
        prob_home, prob_draw, prob_away = 55.2, 25.1, 19.7 
        
        c1, c2, c3 = st.columns(3)
        c1.metric(label=f"{home_team} Win", value=f"{prob_home}%")
        c2.metric(label="Draw", value=f"{prob_draw}%")
        c3.metric(label=f"{away_team} Win", value=f"{prob_away}%")