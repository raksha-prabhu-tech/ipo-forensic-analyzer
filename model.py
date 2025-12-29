# model.py
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def build_anomaly_model(all_df):
    # Fit an IsolationForest on basic financial variables across all firms
    # Use Revenue, CFO, PAT as baseline features (expandable)
    features = all_df[['Revenue','CFO','PAT']].fillna(0).values
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    model.fit(X)
    return model, scaler

def composite_score(metrics_dict, iso_score_avg):
    # Create a 0-100 composite score: higher => higher risk
    # metrics_dict contains keys: Beneish_M, Piotroski_F, Altman_Z, Accrual_Ratio, Benford_Dev_Revenues
    # Normalize roughly and combine
    beneish = metrics_dict.get('Beneish_M', 0)
    # Beneish: if > -1.78 => risky. map to 0..1
    beneish_risk = min(max((beneish + 4)/4, 0), 1)
    piot = metrics_dict.get('Piotroski_F', 5)
    piot_risk = 1 - (piot / 9)  # 0..1
    alt = metrics_dict.get('Altman_Z', 3)
    alt_risk = max(0, 1 - (alt / 5))
    accr = metrics_dict.get('Accrual_Ratio', 0)
    accr_risk = min(max(accr / 0.5, 0), 1)
    benf = metrics_dict.get('Benford_Dev_Revenues', 0)
    benf_risk = min(benf / 0.3, 1)
    iso_norm = (1 - (iso_score_avg - (-0.5)) / (0.5 - (-0.5)))  # approximate
    iso_risk = min(max(iso_norm, 0), 1)
    # weights
    w = {'beneish':0.25, 'piot':0.2, 'alt':0.2, 'accr':0.15, 'benf':0.1, 'iso':0.1}
    score = (beneish_risk*w['beneish'] + piot_risk*w['piot'] + alt_risk*w['alt'] +
             accr_risk*w['accr'] + benf_risk*w['benf'] + iso_risk*w['iso'])
    return score * 100
