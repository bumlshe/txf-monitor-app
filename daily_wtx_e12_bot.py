import os
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import numpy as np

LINE_CHANNEL_TOKEN = os.environ.get("LINE_CHANNEL_TOKEN", "").strip()
LINE_USER_ID       = os.environ.get("LINE_USER_ID", "").strip()

# 帳戶權益追蹤設定 (WTX_WantGoo & G1_B_ATR 180MA 各 1 口小台)
EQUITY_START_DATE = pd.Timestamp("2027-01-01")
INITIAL_EQUITY    = 770_000.0
MINI_POINT_VALUE  = 50.0


def fetch_wtx_data():
    """從 FinMind API 抓取 2019 年起台指期 (TX) 純日盤主連連續月資料"""
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {"dataset": "TaiwanFuturesDaily", "data_id": "TX", "start_date": "2019-01-01"}
    data = requests.get(url, params=params, timeout=30).json()
    if data.get("msg") != "success":
        raise RuntimeError(f"FinMind API 失敗: {data}")
    df = pd.DataFrame(data["data"])
    df["volume"] = df["volume"].astype(float)
    if "trading_session" in df.columns:
        df = df[df["trading_session"] != "after_market"].copy()
    idx = df.groupby("date")["volume"].idxmax()
    df_c = df.loc[idx].copy().rename(columns={
        "date": "Date", "open": "Open", "max": "High", "min": "Low", "close": "Close", "volume": "Volume"
    })
    df_c["Date"] = pd.to_datetime(df_c["Date"])
    df_c = df_c.sort_values("Date").reset_index(drop=True)
    return df_c[["Date", "Open", "High", "Low", "Close", "Volume"]]


def calc_ema_bands(df, n3, n1, n2, xb, xs):
    """通用改良型雙 EMA 軌道計算器"""
    high_base = df["High"].rolling(window=n3).mean().to_numpy(dtype=np.float64)
    low_base  = df["Low"].rolling(window=n3).mean().to_numpy(dtype=np.float64)
    alpha1 = 2.0 / (n1 + 1.0)
    alpha2 = 2.0 / (n2 + 1.0)
    up = np.zeros(len(df), dtype=np.float64)
    lo = np.zeros(len(df), dtype=np.float64)
    start = n3 - 1
    if len(df) > start:
        up[start] = high_base[start]
        lo[start] = low_base[start]
        for t in range(start + 1, len(df)):
            up[t] = up[t - 1] + alpha1 * (high_base[t] - up[t - 1])
            lo[t] = lo[t - 1] + alpha2 * (low_base[t] - lo[t - 1])
    return up + float(xb), lo + float(xs)


def prep_indicators(df):
    """計算 20日 ATR、結算日、均線與各策略軌道指標"""
    df = df.copy()
    df["TR"] = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = df["TR"].rolling(20).mean()
    df["Is_Settlement"] = (df["Date"].dt.weekday == 2) & (df["Date"].dt.day.between(15, 21))

    # 原有三旗艦軌道
    df["Long_Ref_WG"], df["Short_Ref_WG"] = calc_ema_bands(df, 5, 2, 3, -56, -38)
    df["Long_Ref_4"],  df["Short_Ref_4"]  = calc_ema_bands(df, 5, 2, 2, 16, -16)
    df["Trend_MA_20"]                     = df["Close"].rolling(window=20).mean()
    df["Long_Ref_5"],  df["Short_Ref_5"]  = calc_ema_bands(df, 3, 5, 5, 0, -48)

    # G1_B_ATR (180MA 趨勢濾網)
    df["Trend_MA_180"]                    = df["Close"].rolling(window=180).mean()

    # TXF_4 / TXF_5 Touch 優化版軌道
    df["Long_Ref_4T"], df["Short_Ref_4T"] = calc_ema_bands(df, 4, 2, 2, -40, -60)
    df["Long_Ref_5T"], df["Short_Ref_5T"] = calc_ema_bands(df, 3, 3, 3, 0, -60)
    return df


def calc_e12_risk_levels(mode, entry_price, atr_val, direction):
    """計算 E-12-1 策略進場後的停損價、停利價與點數幅度"""
    if direction == "Long":
        if mode == "PROV3":
            sl_dist = min(atr_val * 1.3, 250.0, entry_price * 0.025)
            tp_dist = 2500.0
        else:
            sl_dist = min(atr_val * 1.0, entry_price * 0.015)
            tp_dist = min(atr_val * 6.5, entry_price * 0.075)
        return entry_price - sl_dist, entry_price + tp_dist, sl_dist, tp_dist
    else:
        if mode == "PROV3":
            sl_dist = min(atr_val * 1.0, entry_price * 0.025)
            tp_dist = min(300.0, atr_val * 2.0)
        else:
            sl_dist = min(atr_val * 0.8, entry_price * 0.010)
            tp_dist = min(atr_val * 1.5, entry_price * 0.020)
        return entry_price + sl_dist, entry_price - tp_dist, sl_dist, tp_dist


def run_e12_strategy(df, mode="PROV3"):
    """策略一/二: E-12-1 Pro v3 & Optimized"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")
    sim_start = max(df[df["Date"] >= year_start_dt].index[0], 22)
    pst = 0; order_price = 0.0; sl_p = 0.0; emg_p = 0.0; tp_p = 0.0; hi_p = 0.0; lo_p = 0.0
    trades = []

    for num in range(sim_start, len(df)):
        curr_date = df.loc[num, "Date"]
        o, h, l, c = df.loc[num, ["Open", "High", "Low", "Close"]]
        is_settle = df.loc[num, "Is_Settlement"]
        atr = df.loc[num - 1, "ATR"]
        last_c = df.loc[num - 1, "Close"]
        dif = abs(df.loc[num - 2, "Close"] - df.loc[num - 2, "Open"])
        exited = False

        buy_off = -80 if mode == "PROV3" else -40
        sell_off = 400 if mode == "PROV3" else 350
        body_min = 100 if mode == "PROV3" else max(80, last_c * 0.0025)
        long_val = (df.loc[num - 2, "High"] + last_c) / 2 + buy_off
        shot_val = (df.loc[num - 2, "Low"] + last_c) / 2 + sell_off

        if pst == 1:
            hi_p = max(hi_p, h)
            be_mult, be_lock = (1.5, 50) if mode == "PROV3" else (1.6, 20)
            eff_sl = max(sl_p, order_price + be_lock) if (hi_p - order_price >= be_mult * atr) else sl_p
            ex = None; ex_type = ""
            if is_settle: ex, ex_type = c, "結算平倉"
            elif mode == "PROV3":
                if o <= eff_sl: ex, ex_type = o, "跳空停損"
                elif l <= eff_sl: ex, ex_type = eff_sl, ("保本出場" if eff_sl > sl_p else "觸價停損")
                elif o >= tp_p: ex, ex_type = o, "跳空停利"
                elif h >= tp_p: ex, ex_type = tp_p, "觸價停利"
            else:
                if o >= tp_p: ex, ex_type = o, "跳空停利"
                elif h >= tp_p: ex, ex_type = tp_p, "觸價停利"
                elif o <= emg_p: ex, ex_type = o, "跳空熔斷"
                elif l <= emg_p: ex, ex_type = emg_p, "盤中熔斷"
                elif o <= eff_sl: ex, ex_type = o, "跳空停損"
                elif c <= eff_sl: ex, ex_type = c, ("保本收盤" if eff_sl > sl_p else "收盤停損")
            if ex is not None:
                pts = (ex - order_price) - 2
                trades.append({"Dir": "多單", "Entry": order_price, "ExitDate": curr_date, "Exit": ex, "Pts": pts, "Type": ex_type})
                pst = 0; exited = True

        elif pst == -1:
            lo_p = min(lo_p, l)
            be_mult, be_lock = (1.5, 50) if mode == "PROV3" else (1.6, 20)
            eff_sl = min(sl_p, order_price - be_lock) if (order_price - lo_p >= be_mult * atr) else sl_p
            ex = None; ex_type = ""
            if is_settle: ex, ex_type = c, "結算平倉"
            elif mode == "PROV3":
                if o >= eff_sl: ex, ex_type = o, "跳空停損"
                elif h >= eff_sl: ex, ex_type = eff_sl, ("保本出場" if eff_sl < sl_p else "觸價停損")
                elif o <= tp_p: ex, ex_type = o, "跳空停利"
                elif l <= tp_p: ex, ex_type = tp_p, "觸價停利"
            else:
                if o <= tp_p: ex, ex_type = o, "跳空停利"
                elif l <= tp_p: ex, ex_type = tp_p, "觸價停利"
                elif o >= emg_p: ex, ex_type = o, "跳空熔斷"
                elif h >= emg_p: ex, ex_type = emg_p, "盤中熔斷"
                elif o >= eff_sl: ex, ex_type = o, "跳空停損"
                elif c >= eff_sl: ex, ex_type = c, ("保本收盤" if eff_sl < sl_p else "收盤停損")
            if ex is not None:
                pts = (order_price - ex) - 2
                trades.append({"Dir": "空單", "Entry": order_price, "ExitDate": curr_date, "Exit": ex, "Pts": pts, "Type": ex_type})
                pst = 0; exited = True

        if pst == 0 and not exited and dif >= body_min:
            if o > long_val: pst, order_price = 1, o
            elif h > long_val > o: pst, order_price = 1, long_val
            if pst == 1:
                hi_p = order_price
                sl_p, tp_p, _, _ = calc_e12_risk_levels(mode, order_price, atr, "Long")
                emg_p = order_price * 0.98
            elif o < shot_val: pst, order_price = -1, o
            elif l < shot_val < o: pst, order_price = -1, shot_val
            if pst == -1:
                lo_p = order_price
                sl_p, tp_p, _, _ = calc_e12_risk_levels(mode, order_price, atr, "Short")
                emg_p = order_price * 1.014

            if pst != 0:
                ex = None; ex_type = ""
                if pst == 1:
                    if mode == "PROV3" and l <= sl_p: ex, ex_type = sl_p, "當日停損"
                    elif mode != "PROV3" and l <= emg_p: ex, ex_type = emg_p, "當日熔斷"
                    elif mode != "PROV3" and c <= sl_p: ex, ex_type = c, "當日收盤損"
                    elif h >= tp_p: ex, ex_type = tp_p, "當日停利"
                else:
                    if mode == "PROV3" and h >= sl_p: ex, ex_type = sl_p, "當日停損"
                    elif mode != "PROV3" and h >= emg_p: ex, ex_type = emg_p, "當日熔斷"
                    elif mode != "PROV3" and c >= sl_p: ex, ex_type = c, "當日收盤損"
                    elif l <= tp_p: ex, ex_type = tp_p, "當日停利"
                if ex is not None:
                    pts = ((ex - order_price) * pst) - 2
                    trades.append({
                        "Dir": "多單" if pst == 1 else "空單",
                        "Entry": order_price, "ExitDate": curr_date, "Exit": ex, "Pts": pts, "Type": ex_type
                    })
                    pst = 0

    last_row = df.iloc[-1]
    prev_row = df.iloc[-2]
    last_c = float(last_row["Close"])
    last_atr = float(last_row["ATR"])

    next_dif = abs(float(last_row["Close"]) - float(last_row["Open"]))
    next_body_min = 100.0 if mode == "PROV3" else max(80.0, last_c * 0.0025)
    can_enter_next = next_dif >= next_body_min

    next_long = (float(prev_row["High"]) + last_c) / 2 + (-80 if mode == "PROV3" else -40)
    next_short = (float(prev_row["Low"]) + last_c) / 2 + (400 if mode == "PROV3" else 350)

    l_sl, l_tp, l_sl_pts, l_tp_pts = calc_e12_risk_levels(mode, next_long, last_atr, "Long")
    s_sl, s_tp, s_sl_pts, s_tp_pts = calc_e12_risk_levels(mode, next_short, last_atr, "Short")
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_price, "sl": sl_p, "tp": tp_p,
        "next_long": next_long, "l_sl": l_sl, "l_tp": l_tp,
        "next_short": next_short, "s_sl": s_sl, "s_tp": s_tp,
        "can_enter_next": can_enter_next, "next_dif": next_dif, "next_body_min": next_body_min,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in trades), "trades": len(trades),
        "atr": last_atr, "close": last_c
    }


def run_wantgoo_strategy(df):
    """策略三: WTX_WantGoo 歸原指標 (T-1 觸價掛單 + 200保本)"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")
    pst = 0; order_px = 0.0; order_dt = None
    tp = 0.0; sl = 0.0; highest_p = 0.0; lowest_p = 0.0; last_dir = 0
    trades = []

    for num in range(7, len(df)):
        curr_date  = df.loc[num, "Date"]
        curr_open  = float(df.loc[num, "Open"])
        curr_high  = float(df.loc[num, "High"])
        curr_low   = float(df.loc[num, "Low"])
        curr_close = float(df.loc[num, "Close"])
        is_settle  = df.loc[num, "Is_Settlement"]
        ref_long   = float(df.loc[num - 1, "Long_Ref_WG"])
        ref_short  = float(df.loc[num - 1, "Short_Ref_WG"])
        exited_today = False

        if pst != 0 and order_dt != curr_date:
            exit_px = None; exit_type = ""
            if pst == 1:
                highest_p = max(highest_p, curr_high)
                eff_sl = max(sl, order_px + 20.0) if (highest_p - order_px >= 200.0) else sl
                if is_settle: exit_px, exit_type = curr_close, "結算平倉"
                elif curr_open >= tp: exit_px, exit_type = curr_open, "跳空停利"
                elif curr_high >= tp: exit_px, exit_type = tp, "觸價停利"
                elif curr_open <= eff_sl: exit_px, exit_type = curr_open, "跳空停損"
                elif curr_low <= eff_sl:
                    exit_px = eff_sl
                    exit_type = "保本出場" if eff_sl > sl else "觸價停損"
            elif pst == -1:
                lowest_p = min(lowest_p, curr_low)
                eff_sl = min(sl, order_px - 20.0) if (order_px - lowest_p >= 200.0) else sl
                if is_settle: exit_px, exit_type = curr_close, "結算平倉"
                elif curr_open <= tp: exit_px, exit_type = curr_open, "跳空停利"
                elif curr_low <= tp: exit_px, exit_type = tp, "觸價停利"
                elif curr_open >= eff_sl: exit_px, exit_type = curr_open, "跳空停損"
                elif curr_high >= eff_sl:
                    exit_px = eff_sl
                    exit_type = "保本出場" if eff_sl < sl else "觸價停損"

            if exit_px is not None:
                pts = (exit_px - order_px) * pst - 2.0
                trades.append({
                    "Dir": "多單" if pst == 1 else "空單",
                    "Entry": order_px, "ExitDate": curr_date, "Exit": exit_px, "Pts": pts, "Type": exit_type
                })
                last_dir = pst
                pst = 0
                exited_today = True

        if pst == 0 and not exited_today:
            if last_dir != 1:
                if curr_open > ref_long:
                    pst = 1; order_px = curr_open; order_dt = curr_date; highest_p = order_px
                elif curr_high > ref_long:
                    pst = 1; order_px = ref_long; order_dt = curr_date; highest_p = order_px
                if pst == 1:
                    tp = order_px + 1600.0; sl = order_px - 200.0

            if pst == 0 and last_dir != -1:
                if curr_open < ref_short:
                    pst = -1; order_px = curr_open; order_dt = curr_date; lowest_p = order_px
                elif curr_low < ref_short:
                    pst = -1; order_px = ref_short; order_dt = curr_date; lowest_p = order_px
                if pst == -1:
                    tp = order_px - 300.0; sl = order_px + 150.0

    last_row = df.iloc[-1]
    last_c = float(last_row["Close"])
    next_long = float(last_row["Long_Ref_WG"])
    next_short = float(last_row["Short_Ref_WG"])

    ytd_trades = [t for t in trades if t["ExitDate"] >= year_start_dt]
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_px, "sl": sl, "tp": tp,
        "last_dir": last_dir,
        "next_long": next_long, "l_sl": next_long - 200.0, "l_tp": next_long + 1600.0,
        "next_short": next_short, "s_sl": next_short + 150.0, "s_tp": next_short - 300.0,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in ytd_trades), "trades": len(ytd_trades), "close": last_c
    }


def run_txf_band_strategy(df, strat_code="TXF4"):
    """策略四/五: TXF_4 (20MA趨勢收盤確認) & TXF_5 (歸原雙向收盤確認)"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")
    pst = 0; order_px = 0.0; tp = 0.0; sl = 0.0
    trades = []

    if strat_code == "TXF4":
        long_col, short_col = "Long_Ref_4", "Short_Ref_4"
        tp_pts, sl_pts, start_idx = 450.0, 300.0, 20
    else:
        long_col, short_col = "Long_Ref_5", "Short_Ref_5"
        tp_pts, sl_pts, start_idx = 450.0, 220.0, 3

    for num in range(start_idx, len(df)):
        curr_date  = df.loc[num, "Date"]
        curr_open  = float(df.loc[num, "Open"])
        curr_high  = float(df.loc[num, "High"])
        curr_low   = float(df.loc[num, "Low"])
        curr_close = float(df.loc[num, "Close"])

        if pst == 1:
            ex = None; ex_type = ""
            if curr_open >= tp: ex, ex_type = curr_open, "跳空停利"
            elif curr_high >= tp: ex, ex_type = tp, "觸價停利"
            elif curr_open <= sl: ex, ex_type = curr_open, "跳空停損"
            elif curr_low <= sl: ex, ex_type = sl, "觸價停損"
            if ex is not None:
                trades.append({"Dir": "多單", "Entry": order_px, "ExitDate": curr_date, "Exit": ex, "Pts": ex - order_px, "Type": ex_type})
                pst = 0
        elif pst == -1:
            ex = None; ex_type = ""
            if curr_open <= tp: ex, ex_type = curr_open, "跳空停利"
            elif curr_low <= tp: ex, ex_type = tp, "觸價停利"
            elif curr_open >= sl: ex, ex_type = curr_open, "跳空停損"
            elif curr_high >= sl: ex, ex_type = sl, "觸價停損"
            if ex is not None:
                trades.append({"Dir": "空單", "Entry": order_px, "ExitDate": curr_date, "Exit": ex, "Pts": order_px - ex, "Type": ex_type})
                pst = 0

        last_cl        = float(df.loc[num - 1, "Close"])
        curr_long_ref  = float(df.loc[num, long_col])
        last_long_ref  = float(df.loc[num - 1, long_col])
        curr_short_ref = float(df.loc[num, short_col])
        last_short_ref = float(df.loc[num - 1, short_col])

        if strat_code == "TXF4":
            curr_ma = float(df.loc[num, "Trend_MA_20"])
            cond_buy  = (curr_close > curr_long_ref) and (last_cl <= last_long_ref) and (curr_close > curr_ma)
            cond_sell = (curr_close < curr_short_ref) and (last_cl >= last_short_ref) and (curr_close < curr_ma)
        else:
            cond_buy  = (curr_close > curr_long_ref) and (last_cl <= last_long_ref)
            cond_sell = (curr_close < curr_short_ref) and (last_cl >= last_short_ref)

        if cond_buy:
            if pst == -1:
                trades.append({"Dir": "空單", "Entry": order_px, "ExitDate": curr_date, "Exit": curr_close, "Pts": order_px - curr_close, "Type": "反手做多"})
                pst = 0
            if pst == 0:
                pst = 1; order_px = curr_close
                tp = order_px + tp_pts; sl = order_px - sl_pts
        elif cond_sell:
            if pst == 1:
                trades.append({"Dir": "多單", "Entry": order_px, "ExitDate": curr_date, "Exit": curr_close, "Pts": curr_close - order_px, "Type": "反手做空"})
                pst = 0
            if pst == 0:
                pst = -1; order_px = curr_close
                tp = order_px - tp_pts; sl = order_px + sl_pts

    last_row = df.iloc[-1]
    last_c = float(last_row["Close"])
    long_ref = float(last_row[long_col])
    short_ref = float(last_row[short_col])
    ma_val = float(last_row["Trend_MA_20"]) if strat_code == "TXF4" else None

    ytd_trades = [t for t in trades if t["ExitDate"] >= year_start_dt]
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_px, "sl": sl, "tp": tp,
        "long_ref": long_ref, "short_ref": short_ref, "ma_val": ma_val,
        "tp_pts": tp_pts, "sl_pts": sl_pts,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in ytd_trades), "trades": len(ytd_trades), "close": last_c
    }


def run_g1_b_atr_180ma_strategy(df):
    """策略六: G1_B_ATR (180MA 趨勢濾網 + 無未來函數極值更新 + 正確出場順序)"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")

    LONG_SL_ATR_MULT       = 1.0
    LONG_TRAIL_START_MULT  = 6.0
    LONG_TRAIL_CB_MULT     = 1.2
    SHORT_SL_ATR_MULT      = 0.6
    SHORT_TRAIL_START_MULT = 8.0
    SHORT_TRAIL_CB_MULT    = 0.5
    SLIPPAGE_PTS           = 2.0

    start_idx = 182
    pst = 0; order_price = 0.0; highest_p = 0.0; lowest_p = 0.0
    cur_sl_dist = 0.0; cur_trail_start_dist = 0.0; cur_trail_cb_dist = 0.0
    trades = []

    for num in range(start_idx, len(df)):
        curr_date  = df.loc[num, "Date"]
        curr_open  = float(df.loc[num, "Open"])
        curr_high  = float(df.loc[num, "High"])
        curr_low   = float(df.loc[num, "Low"])
        curr_close = float(df.loc[num, "Close"])
        is_settle  = df.loc[num, "Is_Settlement"]
        curr_atr   = float(df.loc[num - 1, "ATR"])

        last_open  = float(df.loc[num - 1, "Open"])
        last_close = float(df.loc[num - 1, "Close"])
        last_trend = float(df.loc[num - 1, "Trend_MA_180"])

        dif = last_close - last_open
        can_long  = (last_close >= last_trend)
        can_short = (last_close < last_trend)

        exited_today = False
        opened_at_open = False

        # --- (1) 在倉出場：開盤反手 -> 盤中停損/移動停利 -> 結算收盤 (僅用昨日為止極值) ---
        if pst != 0:
            exit_price = None; exit_type = ""
            best = highest_p if pst == 1 else lowest_p
            max_gain = (best - order_price) * pst
            stop = order_price - pst * cur_sl_dist
            if max_gain >= cur_trail_start_dist:
                trail = best - pst * cur_trail_cb_dist
                stop = max(stop, trail) if pst == 1 else min(stop, trail)

            rev = ((pst == 1 and can_short and curr_open < last_close and dif > 0) or
                   (pst == -1 and can_long and curr_open > last_close and dif < 0))
            hit = (curr_low <= stop) if pst == 1 else (curr_high >= stop)

            if rev:
                exit_price, exit_type = curr_open, ("反手做空" if pst == 1 else "反手做多")
            elif hit:
                exit_price = min(curr_open, stop) if pst == 1 else max(curr_open, stop)
                exit_type = "移動停利" if max_gain >= cur_trail_start_dist else "停損"
            elif is_settle:
                exit_price, exit_type = curr_close, "結算平倉"

            if exit_price is not None:
                pts = (exit_price - order_price) * pst - SLIPPAGE_PTS
                trades.append({
                    "Dir": "多單" if pst == 1 else "空單",
                    "Entry": order_price, "ExitDate": curr_date, "Exit": exit_price, "Pts": pts, "Type": exit_type
                })
                if exit_type in ("反手做空", "反手做多"):
                    pst = -pst
                    order_price = curr_open
                    highest_p = curr_open
                    lowest_p = curr_open
                    opened_at_open = True
                    if pst == 1:
                        cur_sl_dist = LONG_SL_ATR_MULT * curr_atr
                        cur_trail_start_dist = LONG_TRAIL_START_MULT * curr_atr
                        cur_trail_cb_dist = LONG_TRAIL_CB_MULT * curr_atr
                    else:
                        cur_sl_dist = SHORT_SL_ATR_MULT * curr_atr
                        cur_trail_start_dist = SHORT_TRAIL_START_MULT * curr_atr
                        cur_trail_cb_dist = SHORT_TRAIL_CB_MULT * curr_atr
                else:
                    pst = 0
                    exited_today = True

        # --- (2) 空手建立部位 ---
        if pst == 0 and not exited_today:
            if can_long and (curr_open > last_close and dif < 0):
                pst = 1; order_price = curr_open; highest_p = curr_open; lowest_p = curr_open
                opened_at_open = True
                cur_sl_dist = LONG_SL_ATR_MULT * curr_atr
                cur_trail_start_dist = LONG_TRAIL_START_MULT * curr_atr
                cur_trail_cb_dist = LONG_TRAIL_CB_MULT * curr_atr
            elif can_short and (curr_open < last_close and dif > 0):
                pst = -1; order_price = curr_open; highest_p = curr_open; lowest_p = curr_open
                opened_at_open = True
                cur_sl_dist = SHORT_SL_ATR_MULT * curr_atr
                cur_trail_start_dist = SHORT_TRAIL_START_MULT * curr_atr
                cur_trail_cb_dist = SHORT_TRAIL_CB_MULT * curr_atr

        # --- (3) 開盤當日停損檢查 ---
        if opened_at_open and pst != 0:
            if pst == 1:
                sl_px = order_price - cur_sl_dist
                if curr_low <= sl_px:
                    trades.append({"Dir": "多單", "Entry": order_price, "ExitDate": curr_date, "Exit": sl_px, "Pts": (sl_px - order_price) - SLIPPAGE_PTS, "Type": "當日停損"})
                    pst = 0
            else:
                sl_px = order_price + cur_sl_dist
                if curr_high >= sl_px:
                    trades.append({"Dir": "空單", "Entry": order_price, "ExitDate": curr_date, "Exit": sl_px, "Pts": (order_price - sl_px) - SLIPPAGE_PTS, "Type": "當日停損"})
                    pst = 0

        # --- (4) 結算日新建部位於收盤平倉 ---
        if pst != 0 and is_settle:
            pts = (curr_close - order_price) * pst - SLIPPAGE_PTS
            trades.append({
                "Dir": "多單" if pst == 1 else "空單",
                "Entry": order_price, "ExitDate": curr_date, "Exit": curr_close, "Pts": pts, "Type": "結算平倉"
            })
            pst = 0

        # --- (5) 收盤後才更新極值 ---
        if pst != 0:
            highest_p = max(highest_p, curr_high)
            lowest_p = min(lowest_p, curr_low)

    last_row = df.iloc[-1]
    last_c = float(last_row["Close"])
    last_o = float(last_row["Open"])
    last_atr = float(last_row["ATR"])
    last_ma180 = float(last_row["Trend_MA_180"])
    last_dif = last_c - last_o

    eff_sl = 0.0; trail_on = False
    if pst == 1:
        max_gain = highest_p - order_price
        eff_sl = order_price - cur_sl_dist
        if max_gain >= cur_trail_start_dist:
            eff_sl = max(eff_sl, highest_p - cur_trail_cb_dist)
            trail_on = True
    elif pst == -1:
        max_gain = order_price - lowest_p
        eff_sl = order_price + cur_sl_dist
        if max_gain >= cur_trail_start_dist:
            eff_sl = min(eff_sl, lowest_p + cur_trail_cb_dist)
            trail_on = True

    if last_c >= last_ma180 and last_dif < 0:
        next_hint = f"若開盤 > {last_c:,.1f} 做多 (初損約 -{LONG_SL_ATR_MULT * last_atr:.0f}點)"
    elif last_c < last_ma180 and last_dif > 0:
        next_hint = f"若開盤 < {last_c:,.1f} 做空 (初損約 +{SHORT_SL_ATR_MULT * last_atr:.0f}點)"
    else:
        side = "多方區(>=180MA)" if last_c >= last_ma180 else "空方區(<180MA)"
        next_hint = f"{side} | 前K實體不符反轉條件"

    ytd_trades = [t for t in trades if t["ExitDate"] >= year_start_dt]
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_price, "sl": eff_sl, "trail_on": trail_on,
        "ma180": last_ma180, "next_hint": next_hint,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in ytd_trades), "trades": len(ytd_trades), "close": last_c
    }


def run_txf_touch_strategy(df, mode="TXF_5"):
    """策略七/八: TXF_4 / TXF_5 最佳組觸價進場 (T-1 參考軌道 + T+1 停損停利)"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")

    if mode == "TXF_5":
        long_col, short_col = "Long_Ref_5T", "Short_Ref_5T"
        use_ma_filter = False; enforce_alt = True
        long_tp, long_sl, short_tp, short_sl = 1500.0, 180.0, 500.0, 150.0
        use_be = True; be_trigger = 300.0; be_lock = 20.0
    else:
        long_col, short_col = "Long_Ref_4T", "Short_Ref_4T"
        use_ma_filter = True; enforce_alt = False
        long_tp, long_sl, short_tp, short_sl = 1800.0, 260.0, 300.0, 150.0
        use_be = False; be_trigger = 0.0; be_lock = 0.0

    pst = 0; order_px = 0.0; order_dt = None
    tp_px = 0.0; sl_px = 0.0; hp = 0.0; lp = 0.0; last_dir = 0
    trades = []

    for num in range(21, len(df)):
        curr_date = df.loc[num, "Date"]
        o = float(df.loc[num, "Open"])
        h = float(df.loc[num, "High"])
        l = float(df.loc[num, "Low"])
        c = float(df.loc[num, "Close"])
        is_s = df.loc[num, "Is_Settlement"]
        lc = float(df.loc[num - 1, "Close"])
        lma = float(df.loc[num - 1, "Trend_MA_20"])
        ref_l = float(df.loc[num - 1, long_col])
        ref_s = float(df.loc[num - 1, short_col])
        exited_today = False

        if pst != 0 and order_dt != curr_date:
            ex_p, ex_t = None, ""
            if pst == 1:
                hp = max(hp, h)
                eff_sl = max(sl_px, order_px + be_lock) if (use_be and (hp - order_px) >= be_trigger) else sl_px
                if is_s: ex_p, ex_t = c, "結算平倉"
                elif o >= tp_px: ex_p, ex_t = o, "跳空停利"
                elif h >= tp_px: ex_p, ex_t = tp_px, "觸價停利"
                elif o <= eff_sl: ex_p, ex_t = o, "跳空停損"
                elif l <= eff_sl: ex_p, ex_t = eff_sl, ("保本出場" if eff_sl > sl_px else "觸價停損")
            else:
                lp = min(lp, l)
                eff_sl = min(sl_px, order_px - be_lock) if (use_be and (order_px - lp) >= be_trigger) else sl_px
                if is_s: ex_p, ex_t = c, "結算平倉"
                elif o <= tp_px: ex_p, ex_t = o, "跳空停利"
                elif l <= tp_px: ex_p, ex_t = tp_px, "觸價停利"
                elif o >= eff_sl: ex_p, ex_t = o, "跳空停損"
                elif h >= eff_sl: ex_p, ex_t = eff_sl, ("保本出場" if eff_sl < sl_px else "觸價停損")

            if ex_p is not None:
                pts = (ex_p - order_px) * pst - 2.0
                trades.append({
                    "Dir": "多單" if pst == 1 else "空單",
                    "Entry": order_px, "ExitDate": curr_date, "Exit": ex_p, "Pts": pts, "Type": ex_t
                })
                last_dir = pst
                pst = 0
                exited_today = True

        if pst == 0 and not exited_today:
            can_l = (not enforce_alt or last_dir != 1) and ((not use_ma_filter) or (lc > lma))
            can_s = (not enforce_alt or last_dir != -1) and ((not use_ma_filter) or (lc < lma))
            if can_l:
                if o > ref_l: pst, order_px, order_dt, hp = 1, o, curr_date, o
                elif h > ref_l: pst, order_px, order_dt, hp = 1, ref_l, curr_date, ref_l
                if pst == 1:
                    tp_px = order_px + long_tp; sl_px = order_px - long_sl
            if pst == 0 and can_s:
                if o < ref_s: pst, order_px, order_dt, lp = -1, o, curr_date, o
                elif l < ref_s: pst, order_px, order_dt, lp = -1, ref_s, curr_date, ref_s
                if pst == -1:
                    tp_px = order_px - short_tp; sl_px = order_px + short_sl

    last_row = df.iloc[-1]
    last_c = float(last_row["Close"])
    next_l = float(last_row[long_col])
    next_s = float(last_row[short_col])
    last_ma = float(last_row["Trend_MA_20"])
    ytd_trades = [t for t in trades if t["ExitDate"] >= year_start_dt]
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_px, "sl": sl_px, "tp": tp_px,
        "last_dir": last_dir, "enforce_alt": enforce_alt, "use_ma_filter": use_ma_filter,
        "ma20": last_ma,
        "next_long": next_l, "l_sl": next_l - long_sl, "l_tp": next_l + long_tp,
        "next_short": next_s, "s_sl": next_s + short_sl, "s_tp": next_s - short_tp,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in ytd_trades), "trades": len(ytd_trades), "close": last_c
    }


def calc_equity_tracker(r_wg, r_g1):
    """計算自 2027-01-01 起算：Wantgoo & G1_B_ATR (180MA) 各 1 口小台之即時權益"""
    def strat_pnl_since_start(r):
        realized_pts = sum(t["Pts"] for t in r["all_trades"] if t["ExitDate"] >= EQUITY_START_DATE)
        unrealized_pts = (r["close"] - r["order_price"]) * r["pst"] if r["pst"] != 0 else 0.0
        return realized_pts * MINI_POINT_VALUE, unrealized_pts * MINI_POINT_VALUE

    wg_real, wg_unreal = strat_pnl_since_start(r_wg)
    g1_real, g1_unreal = strat_pnl_since_start(r_g1)
    total_pnl = wg_real + wg_unreal + g1_real + g1_unreal
    cur_equity = INITIAL_EQUITY + total_pnl
    return cur_equity, total_pnl, (wg_real + wg_unreal), (g1_real + g1_unreal)


def calc_market_sentiment(strats):
    """統計 8 支策略倉位方向，輸出台指多空指標"""
    n_long = sum(1 for r in strats if r["pst"] == 1)
    n_short = sum(1 for r in strats if r["pst"] == -1)
    n_flat = sum(1 for r in strats if r["pst"] == 0)
    net = n_long - n_short

    if net >= 4:
        label = "🔥 強勢偏多"
    elif net >= 1:
        label = "📈 偏多"
    elif net <= -4:
        label = "❄️ 強勢偏空"
    elif net <= -1:
        label = "📉 偏空"
    else:
        label = "⚖️ 盤整"

    return f"🧭 台指多空指標：{label}（多 {n_long} / 空手 {n_flat} / 空 {n_short}）"


def send_line_push(text):
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"
    }
    payload = {
        "to": LINE_USER_ID,
        "messages": [{"type": "text", "text": text}]
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    if resp.status_code != 200:
        raise RuntimeError(f"LINE 推播失敗 ({resp.status_code}): {resp.text}")
    print("LINE 推播成功！")


if __name__ == "__main__":
    df = prep_indicators(fetch_wtx_data())
    dt_str = df["Date"].max().strftime("%Y-%m-%d")
    tw_now = datetime.now(timezone(timedelta(hours=8)))
    tw_today = tw_now.strftime("%Y-%m-%d")
    is_sunday = tw_now.weekday() == 6  # 0=週一 ... 6=週日
    is_scheduled = os.environ.get("GITHUB_EVENT_NAME") == "schedule"

    # 1. 平日自動排程：最新資料日必須等於台灣今日才發送（週日測試除外）
    if is_scheduled and not is_sunday and dt_str != tw_today:
        print(f"最新資料日為 {dt_str}，非台灣今日 ({tw_today})，自動取消推播。")
        exit(0)

    # 2. 平日防重複推播（週日測試不擋）
    record_file = "last_pushed_date.txt"
    if is_scheduled and not is_sunday and os.path.exists(record_file):
        with open(record_file, "r", encoding="utf-8") as f:
            if f.read().strip() == dt_str:
                print(f"今日 ({dt_str}) 已推播過，自動略過。")
                exit(0)

    # 執行全部 8 支策略
    r_pro = run_e12_strategy(df, "PROV3")
    r_opt = run_e12_strategy(df, "OPT")
    r_wg  = run_wantgoo_strategy(df)
    r_t4  = run_txf_band_strategy(df, "TXF4")
    r_t5  = run_txf_band_strategy(df, "TXF5")
    r_g1  = run_g1_b_atr_180ma_strategy(df)
    r_t4t = run_txf_touch_strategy(df, "TXF_4")
    r_t5t = run_txf_touch_strategy(df, "TXF_5")

    all_strats = [r_pro, r_opt, r_wg, r_t4, r_t5, r_g1, r_t4t, r_t5t]
    sentiment_line = calc_market_sentiment(all_strats)
    cur_eq, total_pnl, wg_pnl, g1_pnl = calc_equity_tracker(r_wg, r_g1)

    def fmt_today(r):
        if not r["today_closed"]:
            return ""
        lines = [
            f"  ★ 今日平倉({t['Dir']}): 進 {t['Entry']:,.1f} → 出 {t['Exit']:,.1f} ({t['Pts']:+.1f}點/{t['Type']})"
            for t in r["today_closed"]
        ]
        return "\n".join(lines) + "\n"

    def fmt_e12(title, r):
        if r["pst"] == 1:
            st = f"【多單】進 {r['order_price']:,.1f} ({r['close'] - r['order_price']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單】進 {r['order_price']:,.1f} ({r['order_price'] - r['close']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        else:
            gate = f"✅實體{r['next_dif']:.0f}≥{r['next_body_min']:.0f}" if r["can_enter_next"] else f"⏸實體{r['next_dif']:.0f}<{r['next_body_min']:.0f}"
            st = f"【空手】{gate}\n▸ 多 {r['next_long']:,.1f} (損{r['l_sl']:,.0f}/利{r['l_tp']:,.0f})\n▸ 空 {r['next_short']:,.1f} (損{r['s_sl']:,.0f}/利{r['s_tp']:,.0f})"
        return f"■ {title}\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_wg(r):
        if r["pst"] == 1:
            st = f"【多單】進 {r['order_price']:,.1f} ({r['close'] - r['order_price']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單】進 {r['order_price']:,.1f} ({r['order_price'] - r['close']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        else:
            ln = "(禁)" if r["last_dir"] == 1 else ""
            sn = "(禁)" if r["last_dir"] == -1 else ""
            st = f"【空手】▸ 多 {r['next_long']:,.1f}{ln} | 空 {r['next_short']:,.1f}{sn}"
        return f"■ 3. WTX_WantGoo 歸原\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_band(title, r):
        if r["pst"] == 1:
            st = f"【多單】進 {r['order_price']:,.1f} ({r['close'] - r['order_price']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單】進 {r['order_price']:,.1f} ({r['order_price'] - r['close']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        else:
            ma_str = f" | 20MA {r['ma_val']:,.0f}" if r["ma_val"] is not None else ""
            st = f"【空手】多軌 {r['long_ref']:,.1f} | 空軌 {r['short_ref']:,.1f}{ma_str}"
        return f"■ {title}\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_g1(r):
        if r["pst"] == 1:
            tl = " [移動停利]" if r["trail_on"] else ""
            st = f"【多單】進 {r['order_price']:,.1f} ({r['close'] - r['order_price']:+.1f}點) | 防線 {r['sl']:,.1f}{tl}"
        elif r["pst"] == -1:
            tl = " [移動停利]" if r["trail_on"] else ""
            st = f"【空單】進 {r['order_price']:,.1f} ({r['order_price'] - r['close']:+.1f}點) | 防線 {r['sl']:,.1f}{tl}"
        else:
            st = f"【空手】180MA {r['ma180']:,.1f}\n▸ {r['next_hint']}"
        return f"■ 6. G1_B_ATR (180MA)\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_touch(title, r):
        if r["pst"] == 1:
            st = f"【多單】進 {r['order_price']:,.1f} ({r['close'] - r['order_price']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單】進 {r['order_price']:,.1f} ({r['order_price'] - r['close']:+.1f}點) | 損 {r['sl']:,.1f} / 利 {r['tp']:,.1f}"
        else:
            ln = "(禁)" if (r["enforce_alt"] and r["last_dir"] == 1) else ""
            sn = "(禁)" if (r["enforce_alt"] and r["last_dir"] == -1) else ""
            st = f"【空手】▸ 多軌 {r['next_long']:,.1f}{ln} | 空軌 {r['next_short']:,.1f}{sn}"
        return f"■ {title}\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    title_prefix = "🧪【週日測試推播】\n" if is_sunday else ""
    msg_text = (
        f"{title_prefix}"
        f"📊 台指期 八策略整合日報 ({dt_str})\n"
        f"收盤: {r_pro['close']:,.1f} | ATR: {r_pro['atr']:,.1f}\n"
        f"{sentiment_line}\n"
        f"━━━━━━━━━━━━━━\n"
        f"💰 權益追蹤 (2027/01/01 起算)\n"
        f"配置: WantGoo & G1_B_ATR(180MA) 各1口小台\n"
        f"起始: NT$ {INITIAL_EQUITY:,.0f} → 目前: NT$ {cur_eq:,.0f}\n"
        f"累計損益: NT$ {total_pnl:+,.0f} (WG {wg_pnl:+,.0f} | G1 {g1_pnl:+,.0f})\n"
        f"━━━━━━━━━━━━━━\n"
        f"{fmt_e12('1. E-12-1 Pro v3', r_pro)}"
        f"{fmt_e12('2. E-12-1 Optimized', r_opt)}"
        f"{fmt_wg(r_wg)}"
        f"{fmt_band('4. TXF_4 (20MA趨勢)', r_t4)}"
        f"{fmt_band('5. TXF_5 (歸原雙向)', r_t5)}"
        f"{fmt_g1(r_g1)}"
        f"{fmt_touch('7. TXF_4 Touch 優化', r_t4t)}"
        f"{fmt_touch('8. TXF_5 Touch 優化', r_t5t)}"
    )
    print(msg_text)
    send_line_push(msg_text)

    if not is_sunday:
        with open(record_file, "w", encoding="utf-8") as f:
            f.write(dt_str)