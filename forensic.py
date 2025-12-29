import numpy as np

# =========================
# 1. FULL BENEISH M-SCORE
# =========================
def beneish_m_score(df):
    if len(df) < 2:
        return None

    df = df.sort_values("Year")
    c, p = df.iloc[-1], df.iloc[-2]

    DSRI = (c["Receivables"]/c["Revenue"]) / (p["Receivables"]/p["Revenue"])
    GMI  = (p["GrossProfit"]/p["Revenue"]) / (c["GrossProfit"]/c["Revenue"])
    AQI  = (1 - (c["CurrentAssets"] + c["PPE"]) / c["TotalAssets"]) / \
           (1 - (p["CurrentAssets"] + p["PPE"]) / p["TotalAssets"])
    SGI  = c["Revenue"] / p["Revenue"]
    DEPI = (p["Depreciation"]/p["PPE"]) / (c["Depreciation"]/c["PPE"])
    SGAI = (c["SG&A"]/c["Revenue"]) / (p["SG&A"]/p["Revenue"])
    LVGI = (c["TotalLiabilities"]/c["TotalAssets"]) / \
           (p["TotalLiabilities"]/p["TotalAssets"])
    TATA = (c["PAT"] - c["CFO"]) / c["TotalAssets"]

    M = (-4.84 +
         0.92*DSRI +
         0.528*GMI +
         0.404*AQI +
         0.892*SGI +
         0.115*DEPI -
         0.172*SGAI +
         4.679*TATA -
         0.327*LVGI)

    return round(M, 3)


# =========================
# 2. FULL PIOTROSKI F-SCORE
# =========================
def piotroski_f_score(df):
    if len(df) < 2:
        return None

    df = df.sort_values("Year")
    c, p = df.iloc[-1], df.iloc[-2]
    score = 0

    # Profitability
    score += 1 if c["PAT"] > 0 else 0
    score += 1 if c["CFO"] > 0 else 0
    score += 1 if (c["PAT"]/c["TotalAssets"]) > (p["PAT"]/p["TotalAssets"]) else 0
    score += 1 if c["CFO"] > c["PAT"] else 0

    # Leverage & Liquidity
    score += 1 if (c["LongTermDebt"]/c["TotalAssets"]) < (p["LongTermDebt"]/p["TotalAssets"]) else 0
    score += 1 if (c["CurrentAssets"]/c["CurrentLiabilities"]) > (p["CurrentAssets"]/p["CurrentLiabilities"]) else 0
    score += 1 if c["SharesOutstanding"] <= p["SharesOutstanding"] else 0

    # Operating Efficiency
    score += 1 if (c["GrossProfit"]/c["Revenue"]) > (p["GrossProfit"]/p["Revenue"]) else 0
    score += 1 if (c["Revenue"]/c["TotalAssets"]) > (p["Revenue"]/p["TotalAssets"]) else 0

    return score


# =========================
# 3. FULL ALTMAN Z-SCORE
# =========================
def altman_z_score(row):
    WC = row["CurrentAssets"] - row["CurrentLiabilities"]
    TA = row["TotalAssets"]
    RE = row["RetainedEarnings"]
    EBIT = row["EBIT"]
    MVE = row["MarketValueEquity"]
    TL = row["TotalLiabilities"]
    Sales = row["Revenue"]

    Z = (1.2 * WC/TA +
         1.4 * RE/TA +
         3.3 * EBIT/TA +
         0.6 * MVE/TL +
         1.0 * Sales/TA)

    return round(Z, 3)


# =========================
# 4. ACCRUAL RATIO
# =========================
def accrual_ratio(row):
    return round((row["PAT"] - row["CFO"]) / row["TotalAssets"], 4)
