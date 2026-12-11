import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import datetime

# Configure page styling first
st.set_page_config(page_title="Premier League Predictor", page_icon="⚽", layout="centered")

# Inject sporty theme CSS (pitch green gradient and card containers with clear input text contrast)
st.markdown(
    """<style>
.stApp {
    background: linear-gradient(135deg, #112d1b 0%, #08140c 100%);
    color: #ffffff;
}
div[data-testid="stMetric"] {
    background-color: #1a4228;
    border: 2px solid #2e7d46;
    border-radius: 10px;
    padding: 15px;
    text-align: center;
}
div[data-testid="stMetricLabel"] {
    color: #a3f7bf !important;
    font-weight: bold;
}
div[data-testid="stMetricValue"] {
    color: #ffffff !important;
}
/* Global typography overrides */
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp span {
    color: #ffffff !important;
}
/* Target input element labels explicitly to make sure they display in white */
label[data-testid="stWidgetLabel"] p, label[data-testid="stWidgetLabel"] {
    color: #ffffff !important;
    font-weight: bold !important;
}
/* Ensure select boxes and date fields have dark, readable text */
.stSelectbox div[data-baseweb="select"] > div {
    color: #111111 !important;
}
/* Force absolute contrast inside all text inputs and datepicker inputs */
.stDateInput input, div[data-baseweb="input"] input, input[type="text"], input[type="date"], .stDateInput div, input {
    color: #111111 !important;
    font-weight: bold !important;
    -webkit-text-fill-color: #111111 !important;
}
.stButton>button {
    background-color: #2e7d46 !important;
    color: white !important;
    font-weight: bold !important;
    border-radius: 20px !important;
    border: none !important;
    padding: 10px 24px !important;
}
.stButton>button:hover {
    background-color: #3f9c5a !important;
}
</style>""",
    unsafe_allow_html=True
)

@st.cache_resource
def load_assets():
    # 1. Initialize empty model and load native JSON
    model = xgb.XGBClassifier()
    model.load_model('xgboost_pl_model.json')

    # 2. Load the historical data
    df = pd.read_csv('master_historical_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return model, df

clf, df_master = load_assets()

# Features list required by XGBoost in order
features = [
    'Home_Rest_Days', 'Away_Rest_Days',
    'Home_Goals_Scored_Rolling_5', 'Home_Goals_Conceded_Rolling_5',
    'Away_Goals_Scored_Rolling_5', 'Away_Goals_Conceded_Rolling_5',
    'Home_Draws_Rolling_5', 'Away_Draws_Rolling_5'
]

def get_latest_stats(team_name, is_home, match_date):
    # Filter matches where this team played either home or away
    team_matches = df_master[(df_master['HomeTeam'] == team_name) | (df_master['AwayTeam'] == team_name)].sort_values('Date').tail(5)

    # Calculate rest days between match date and last match played
    rest_days = (pd.to_datetime(match_date) - team_matches['Date'].iloc[-1]).days

    scored, conceded, draws = [], [], []
    for _, row in team_matches.iterrows():
        if row['HomeTeam'] == team_name:
            scored.append(row['FTHG'])
            conceded.append(row['FTAG'])
        else:
            scored.append(row['FTAG'])
            conceded.append(row['FTHG'])

        if row['FTHG'] == row['FTAG']:
            draws.append(1)
        else:
            draws.append(0)

    prefix = 'Home_' if is_home else 'Away_'
    return {
        f'{prefix}Rest_Days': float(rest_days),
        f'{prefix}Goals_Scored_Rolling_5': float(np.mean(scored)),
        f'{prefix}Goals_Conceded_Rolling_5': float(np.mean(conceded)),
        f'{prefix}Draws_Rolling_5': float(sum(draws))
    }

all_teams = sorted(list(set(df_master['HomeTeam'].tolist() + df_master['AwayTeam'].tolist())))

# --- STREAMLIT UI ---
st.title("⚽ Premier League Match Predictor 🏆")
st.markdown("🚀 Predict upcoming fixtures using our tuned XGBoost model and historical form analysis.")

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("🏠 Home Team", all_teams, index=all_teams.index("Arsenal"))
with col2:
    away_team = st.selectbox("✈️ Away Team", all_teams, index=all_teams.index("Man United"))

match_date = st.date_input("📅 Match Date", datetime.date.today() + datetime.timedelta(days=1))

if st.button("🎯 Run Prediction Engine"):
    if home_team == away_team:
        st.error("Home and Away teams cannot be the same!")
    else:
        try:
            # 1. Compute rolling statistics
            home_stats = get_latest_stats(home_team, True, match_date)
            away_stats = get_latest_stats(away_team, False, match_date)

            # 2. Build model inputs
            input_data = {**home_stats, **away_stats}
            input_df = pd.DataFrame([input_data])[features]

            # 3. Model Inference
            probs = clf.predict_proba(input_df)[0]

            prob_away = float(probs[0] * 100)
            prob_draw = float(probs[1] * 100)
            prob_home = float(probs[2] * 100)

            st.subheader(f"Prediction: {home_team} vs {away_team}")

            c1, c2, c3 = st.columns(3)
            c1.metric(label=f"{home_team} Win", value=f"{prob_home:.2f}%")
            c2.metric(label="Draw", value=f"{prob_draw:.2f}%")
            c3.metric(label=f"{away_team} Win", value=f"{prob_away:.2f}%")

        except Exception as e:
            st.error(f"Inference Error: {e}")
