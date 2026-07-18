import simfin as sf
from simfin.names import *
import pandas as pd
from simfin_base import *

sf.set_api_key('c440b7c9-f4b2-465e-aa39-e9a7d7c766f0')
sf.set_data_dir('data/simfin')

income_df  = sf.load_income(variant='quarterly', market='us')
balance_df = sf.load_balance(variant='quarterly', market='us')
cashflow_df = sf.load_cashflow(variant='quarterly', market='us')

TICKERS = [
    "AAPL", "MSFT", "GOOG", "INTC",      # fixed GOOGL → GOOG, dropped IBM for now
    "JNJ", "PFE", "UNH", "ABT", "MRK",
    "PG", "KO", "WMT", "COST", "MCD",
    "XOM", "CVX", "SLB", "COP", "EOG",
    "CAT", "BA", "GE", "HON", "MMM",
    "V", "MA", "NKE", "SBUX", "AMZN",
    "META", "LMT", "RTX",
]

rows = []


for ticker in TICKERS:
    print(f"Processing {ticker}...")
    try:
        inc = income_df.loc[ticker].sort_index()
        bal = balance_df.loc[ticker].sort_index()
        cf  = cashflow_df.loc[ticker].sort_index()

        periods = inc.index.intersection(bal.index).intersection(cf.index)
        if len(periods) < 2:
            print(f"  Skipping {ticker} — not enough periods")
            continue

        for i in range(1, len(periods)):
            period = periods[i]
            period_prev = periods[i - 1]

            inc_curr = inc.loc[period]
            inc_prev = inc.loc[period_prev]
            bal_curr = bal.loc[period]
            bal_prev = bal.loc[period_prev]
            cf_curr = cf.loc[period]

            scores = get_f_score(inc_curr, bal_curr, cf_curr, inc_prev, bal_prev)

            label = None
            if i < len(periods) - 1:
                period_next = periods[i + 1]

                def compute_eps(inc_row: pd.Series) -> float | None:
                    net_income = inc_row.get('Net Income')          # update name if needed
                    shares = inc_row.get('Shares (Basic)')
                    if net_income is None or not shares or shares == 0:
                        return None
                    return net_income / shares

                eps_curr = compute_eps(inc_curr)
                eps_next = compute_eps(inc.loc[period_next])

                if eps_curr is not None and eps_next is not None and eps_curr != 0:
                    label = 1 if eps_next > eps_curr else 0

            rows.append({
                "ticker":           ticker,
                "period":           period,
                "roa_positive":     scores[0],
                "ocf_positive":     scores[1],
                "d_roa":            scores[2],
                "accruals":         scores[3],
                "d_leverage":       scores[4],
                "d_current_ratio":  scores[5],
                "no_new_shares":    scores[6],
                "d_gross_margin":   scores[7],
                "d_asset_turnover": scores[8],
                "f_score_total":    sum(s for s in scores if s is not None),
                "current_ratio":    get_current_ratio(bal_curr),
                "de_ratio":         get_de_ratio(bal_curr),
                "label":            label,
            })

    except Exception as e:
        print(f"  Error on {ticker}: {e}")
        continue

df = pd.DataFrame(rows)
df.to_csv("data/dataset.csv", index=False)
print(df.head)