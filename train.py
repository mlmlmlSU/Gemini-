import pandas as pd
import numpy as np
import requests
import io
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

def load_data():
    print("Generating dummy football match data...")
    teams = ['Arsenal', 'Aston Villa', 'Bournemouth', 'Brentford', 'Brighton', 
             'Burnley', 'Chelsea', 'Crystal Palace', 'Everton', 'Fulham', 
             'Liverpool', 'Luton', 'Man City', 'Man United', 'Newcastle', 
             'Nott\'m Forest', 'Sheff Utd', 'Tottenham', 'West Ham', 'Wolves']
    
    np.random.seed(42)
    data = []
    
    # Generate random matches
    for _ in range(1000):
        home_team, away_team = np.random.choice(teams, 2, replace=False)
        # Determine result probabilistically just for the dummy data
        # H, D, A
        r = np.random.rand()
        if r < 0.45:
            ftr = 'H'
        elif r < 0.7:
            ftr = 'D'
        else:
            ftr = 'A'
            
        data.append({
            'HomeTeam': home_team,
            'AwayTeam': away_team,
            'FTR': ftr,
            'B365H': np.random.uniform(1.2, 5.0),
            'B365D': np.random.uniform(2.5, 6.0),
            'B365A': np.random.uniform(1.5, 10.0)
        })
        
    df = pd.DataFrame(data)
    return df

def preprocess_data(df):
    # FTR is Full Time Result (H=Home Win, D=Draw, A=Away Win)
    # We will use HomeTeam and AwayTeam as categorical features
    # Let's keep it simple for this example
    df = df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTR'])
    
    le_team = LabelEncoder()
    # Combine Home and Away to fit the encoder on all teams
    all_teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
    le_team.fit(all_teams)
    
    df['HomeTeam_Encoded'] = le_team.transform(df['HomeTeam'])
    df['AwayTeam_Encoded'] = le_team.transform(df['AwayTeam'])
    
    # We can also add some basic odds features if they exist, e.g., B365H, B365D, B365A
    features = ['HomeTeam_Encoded', 'AwayTeam_Encoded']
    
    if 'B365H' in df.columns and 'B365D' in df.columns and 'B365A' in df.columns:
        df['B365H'] = df['B365H'].fillna(df['B365H'].mean())
        df['B365D'] = df['B365D'].fillna(df['B365D'].mean())
        df['B365A'] = df['B365A'].fillna(df['B365A'].mean())
        features.extend(['B365H', 'B365D', 'B365A'])
    
    X = df[features]
    y = df['FTR']
    
    return X, y, le_team

def main():
    df = load_data()
    X, y, le_team = preprocess_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Gradient Boosting model...")
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model and label encoder
    joblib.dump(model, 'gb_football_model.joblib')
    joblib.dump(le_team, 'label_encoder.joblib')
    print("Model and Label Encoder saved successfully.")

if __name__ == "__main__":
    main()
