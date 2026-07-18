import yfinance as yf
import pandas as pd
import numpy as np


def get_f_score(t: yf.Ticker, year_idx: int) -> list:
    info = t.info
    bs = t.balance_sheet
    inc = t.income_stmt
    cf = t.cash_flow


    scores = [None] * 9

    if bs.shape[1] < year_idx + 2 or inc.shape[1] < year_idx + 2:
        return scores


    #--1. ROA > 0---------------
    roa = info.get('returnOnAssets')
    if roa is not None:
        scores[0] = 1 if roa > 0 else 0
    elif "Net Income" in inc.index and "Total Assets" in bs.index:
        net_income = inc.loc["Net Income"].iloc[year_idx]
        total_assets = bs.loc["Total Assets"].iloc[year_idx]
        roa_current = net_income / total_assets if total_assets != 0 else None
        scores[0] = 1 if (roa_current and roa_current > 0) else 0
    else:
        scores[0] = None

    #--2. OCF > 0---------------
    ocf = info.get("operatingCashflow")
    if ocf is not None:
        scores[1] = 1 if ocf > 0 else 0
    elif "Operating Cash Flow" in cf.index:
        ocf = cf.loc["Operating Cash Flow"].iloc[year_idx]
        scores[1] = 1 if ocf > 0 else 0
    else:
        scores[1] = None

    #--3. dROA > 0--------------
    if "Net Income" in inc.index and "Total Assets" in bs.index:
        net_income_curr = inc.loc["Net Income"].iloc[year_idx]
        net_income_prev = inc.loc["Net Income"].iloc[year_idx+1]
        total_assets_curr = bs.loc["Total Assets"].iloc[year_idx]
        total_assets_prev = bs.loc["Total Assets"].iloc[year_idx+1]


        roa_curr = net_income_curr/ total_assets_curr
        roa_prev = net_income_prev / total_assets_prev
        if roa_curr == 0 or roa_prev == 0:
            scores[2] = None
        else:
            scores[2] = 1 if roa_curr > roa_prev else 0
    else:
        scores[2] = None

    #--4. accruals ------------
    if roa and ocf and "Total Assets" in bs.index:
        total_assets = bs.loc["Total Assets"].iloc[year_idx]
        cfo_to_assets = ocf / total_assets if total_assets != 0 else None


        if cfo_to_assets and roa:
            scores[3] = 1 if cfo_to_assets > roa else 0
        else:
            scores[3] = None
    else:
        scores[3] = None

    #--5. d leverage ratio-----
    if "Long Term Debt" in bs.index and "Total Assets" in bs.index:
        ltd_curr = bs.loc["Long Term Debt"].iloc[year_idx]
        ltd_prev = bs.loc["Long Term Debt"].iloc[year_idx+1]
        assets_curr = bs.loc["Total Assets"].iloc[year_idx]
        assets_prev = bs.loc["Total Assets"].iloc[year_idx+1]
 
        lev_curr = ltd_curr / assets_curr if assets_curr != 0 else None
        lev_prev = ltd_prev / assets_prev if assets_prev != 0 else None
 
        if lev_curr is not None and lev_prev is not None:
            scores[4] = 1 if lev_curr < lev_prev else 0
        else:
            scores[4] = None
    else:
        scores[4] = None

    #--6. d current ratio------
    if "Current Assets" in bs.index and "Current Liabilities" in bs.index:
        current_assets_curr = bs.loc["Current Assets"].iloc[year_idx]
        current_assets_prev = bs.loc["Current Assets"].iloc[year_idx+1]
        current_liabilities_curr = bs.loc["Current Liabilities"].iloc[year_idx]
        current_liabilities_prev = bs.loc["Current Liabilities"].iloc[year_idx+1]

        cr_curr = current_assets_curr/current_liabilities_curr if current_liabilities_curr != 0 else None
        cr_prev = current_assets_prev/current_liabilities_prev if current_liabilities_prev != 0 else None

        if cr_curr and cr_prev:
            scores[5] = 1 if cr_curr > cr_prev else 0
        else:
            scores[5] = None
    else:
        scores[5] = None

    #--7. d no. shares---------
    shares_outstanding = info.get("sharesOutstanding")
    if "Ordinary Shares Number" in bs.index:
        shares_curr = bs.loc["Ordinary Shares Number"].iloc[year_idx]
        shares_prev = bs.loc["Ordinary Shares Number"].iloc[year_idx+1]
        scores[6] = 1 if shares_curr <= shares_prev else 0
    elif shares_outstanding is not None and "Ordinary Shares Number" in bs.index:
        shares_prev = bs.loc["Ordinary Shares Number"].iloc[1] if bs.shape[1] >= 2 else None
        if shares_prev is not None:
            scores[6] = 1 if shares_outstanding <= shares_prev else 0
        else:
            scores[6] = None
    else:
        scores[6] = None
    

    #--8. operating efficiency-
    gross_margin = info.get("grossMargins")
    if gross_margin is not None and "Gross Profit" in inc.index and "Total Revenue" in inc.index and inc.shape[1] >= 2:
        gp_prev = inc.loc["Gross Profit"].iloc[year_idx+1]
        rev_prev = inc.loc["Total Revenue"].iloc[year_idx+1]
        gm_prev = gp_prev / rev_prev if rev_prev != 0 else None
 
        if gm_prev is not None:
            scores[7] = 1 if gross_margin > gm_prev else 0
        else:
            scores[7] = None
    elif "Gross Profit" in inc.index and "Total Revenue" in inc.index and inc.shape[1] >= 2:
        gm_curr = inc.loc["Gross Profit"].iloc[0] / inc.loc["Total Revenue"].iloc[year_idx]
        gm_prev = inc.loc["Gross Profit"].iloc[1] / inc.loc["Total Revenue"].iloc[year_idx+1]
        scores[7] = 1 if gm_curr > gm_prev else 0
    else:
        scores[7] = None

    #--9. assets turnover-----
    if "Total Revenue" in inc.index and "Total Assets" in bs.index and inc.shape[1] >= 2 and bs.shape[1] >= 2:
        at_curr = inc.loc["Total Revenue"].iloc[0] / bs.loc["Total Assets"].iloc[year_idx]
        at_prev = inc.loc["Total Revenue"].iloc[1] / bs.loc["Total Assets"].iloc[year_idx+1]
        scores[8] = 1 if at_curr > at_prev else 0
    else:
        scores[8] = None

    return scores


def get_current_ratio(t: yf.Ticker, year_idx: int) -> float | None:
    bs = t.balance_sheet

    if "Current Assets" in bs.index and "Current Liabilities" in bs.index:
        current_assets_curr = bs.loc["Current Assets"].iloc[year_idx]
        current_liabilities_curr = bs.loc["Current Liabilities"].iloc[year_idx]

        if current_liabilities_curr != 0:
            return current_assets_curr/current_liabilities_curr
        else:
            return None

    return None

def get_de_ratio(t: yf.Ticker, year_idx: int = 0) -> float | None:
    bs = t.balance_sheet
    if bs.empty:
        return None
    if "Total Debt" not in bs.index or "Stockholders Equity" not in bs.index:
        return None
    debt = bs.loc["Total Debt"].iloc[year_idx]
    equity = bs.loc["Stockholders Equity"].iloc[year_idx]
    return debt / equity if equity != 0 else None