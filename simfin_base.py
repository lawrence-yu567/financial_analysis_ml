import pandas as pd
import numpy as np

def get_f_score(income: pd.Series, balance: pd.Series, 
                cashflow: pd.Series, income_prev: pd.Series, 
                balance_prev: pd.Series) -> list:

    scores = [None] * 9

    try:
        # --1. ROA > 0
        net_income = income.get('Net Income')
        total_assets = balance.get('Total Assets')
        if net_income is not None and total_assets:
            scores[0] = 1 if (net_income / total_assets) > 0 else 0

        # --2. OCF > 0
        ocf = cashflow.get('Net Cash from Operating Activities')
        if ocf is not None:
            scores[1] = 1 if ocf > 0 else 0

        # --3. dROA > 0
        net_income_prev = income_prev.get('Net Income')
        total_assets_prev = balance_prev.get('Total Assets')
        if all(v is not None for v in [net_income, total_assets, net_income_prev, total_assets_prev]):
            roa_curr = net_income / total_assets
            roa_prev = net_income_prev / total_assets_prev
            scores[2] = 1 if roa_curr > roa_prev else 0

        # --4. Accruals (OCF/Assets > ROA)
        if all(v is not None for v in [ocf, total_assets, net_income]):
            scores[3] = 1 if (ocf / total_assets) > (net_income / total_assets) else 0

        # --5. dLeverage
        ltd_curr = balance.get('Long Term Debt', 0) or 0
        ltd_prev = balance_prev.get('Long Term Debt', 0) or 0
        if total_assets and total_assets_prev:
            scores[4] = 1 if (ltd_curr / total_assets) < (ltd_prev / total_assets_prev) else 0

        # --6. dCurrent Ratio
        ca_curr = balance.get('Total Current Assets')
        cl_curr = balance.get('Total Current Liabilities')
        ca_prev = balance_prev.get('Total Current Assets')
        cl_prev = balance_prev.get('Total Current Liabilities')
        if all(v is not None for v in [ca_curr, cl_curr, ca_prev, cl_prev]) and cl_curr and cl_prev:
            scores[5] = 1 if (ca_curr / cl_curr) > (ca_prev / cl_prev) else 0

        # --7. No new shares
        shares_curr = balance.get('Shares (Basic)')
        shares_prev = balance_prev.get('Shares (Basic)')
        if shares_curr is not None and shares_prev is not None:
            scores[6] = 1 if shares_curr <= shares_prev else 0

        # --8. dGross Margin
        gp_curr = income.get('Gross Profit')
        rev_curr = income.get('Revenue')
        gp_prev = income_prev.get('Gross Profit')
        rev_prev = income_prev.get('Revenue')
        if all(v is not None for v in [gp_curr, rev_curr, gp_prev, rev_prev]) and rev_curr and rev_prev:
            scores[7] = 1 if (gp_curr / rev_curr) > (gp_prev / rev_prev) else 0

        # --9. dAsset Turnover
        if all(v is not None for v in [rev_curr, total_assets, rev_prev, total_assets_prev]):
            scores[8] = 1 if (rev_curr / total_assets) > (rev_prev / total_assets_prev) else 0

    except Exception as e:
        print(f"  F-score error: {e}")

    return scores


def get_current_ratio(balance: pd.Series) -> float | None:
    ca = balance.get('Total Current Assets')
    cl = balance.get('Total Current Liabilities')
    if ca is not None and cl:
        return ca / cl
    return None


def get_de_ratio(balance: pd.Series) -> float | None:
    debt = balance.get('Total Debt', balance.get('Long Term Debt'))
    equity = balance.get('Total Equity', balance.get('Stockholders Equity'))
    
    if debt is None or equity is None:
        return None
    if equity <= 0:  # negative or zero equity — ratio is meaningless
        return None
    
    return debt / equity