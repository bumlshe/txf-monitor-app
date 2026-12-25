import os
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import numpy as np

LINE_CHANNEL_TOKEN = os.environ.get("LINE_CHANNEL_TOKEN", "").strip()
LINE_USER_ID       = os.environ.get("LINE_USER_ID", "").strip()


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
    """通用改良型雙 EMA 軌道計算器 (與 Portfolio_Triple_Dashboard_GUI 一致)"""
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
    """計算 20日 ATR、結算日與三旗艦策略軌道指標"""
    df = df.copy()
    df["TR"] = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = df["TR"].rolling(20).mean()
    df["Is_Settlement"] = (df["Date"].dt.weekday == 2) & (df["Date"].dt.day.between(15, 21))

    # 三旗艦策略軌道指標 (全域歷史計算確保 EMA 遞迴收斂一致)
    df["Long_Ref_WG"], df["Short_Ref_WG"] = calc_ema_bands(df, 5, 2, 3, -56, -38)
    df["Long_Ref_4"],  df["Short_Ref_4"]  = calc_ema_bands(df, 5, 2, 2, 16, -16)
    df["Trend_MA_4"]                      = df["Close"].rolling(window=20).mean()
    df["Long_Ref_5"],  df["Short_Ref_5"]  = calc_ema_bands(df, 3, 5, 5, 0, -48)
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
    """策略一/二: E-12-1 Pro v3 & Optimized (從 2019 起算完整歷史)"""
    max_dt = df["Date"].max()
    year_start_dt = pd.Timestamp(f"{max_dt.year}-01-01")
    sim_start = max(df[df["Date"] >= pd.Timestamp("2019-01-01")].index[0], 22)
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
    last_c = last_row["Close"]
    last_atr = last_row["ATR"]

    next_dif = abs(last_row["Close"] - last_row["Open"])
    next_body_min = 100.0 if mode == "PROV3" else max(80.0, last_c * 0.0025)
    can_enter_next = next_dif >= next_body_min

    next_long = (prev_row["High"] + last_c) / 2 + (-80 if mode == "PROV3" else -40)
    next_short = (prev_row["Low"] + last_c) / 2 + (400 if mode == "PROV3" else 350)

    l_sl, l_tp, l_sl_pts, l_tp_pts = calc_e12_risk_levels(mode, next_long, last_atr, "Long")
    s_sl, s_tp, s_sl_pts, s_tp_pts = calc_e12_risk_levels(mode, next_short, last_atr, "Short")

    ytd_trades = [t for t in trades if t["ExitDate"] >= year_start_dt]
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_price, "sl": sl_p, "tp": tp_p,
        "next_long": next_long, "l_sl": l_sl, "l_tp": l_tp, "l_sl_pts": l_sl_pts, "l_tp_pts": l_tp_pts,
        "next_short": next_short, "s_sl": s_sl, "s_tp": s_tp, "s_sl_pts": s_sl_pts, "s_tp_pts": s_tp_pts,
        "can_enter_next": can_enter_next, "next_dif": next_dif, "next_body_min": next_body_min,
        "today_closed": today_closed,
        "all_trades": trades,
        "tot_pts": sum(t["Pts"] for t in ytd_trades), "trades": len(ytd_trades),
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
            curr_ma = float(df.loc[num, "Trend_MA_4"])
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
    ma_val = float(last_row["Trend_MA_4"]) if strat_code == "TXF4" else None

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


def calc_hist_stats_2019_2025(trades):
    """統計指定策略在 2019–2025 歷年的交易筆數、勝率與總損益點數"""
    h_trades = [
        t for t in trades
        if 2019 <= t["ExitDate"].year <= 2025
    ]
    if len(h_trades) > 0:
        wins = sum(1 for t in h_trades if t["Pts"] > 0)
        wr = wins / len(h_trades) * 100.0
        pts = sum(t["Pts"] for t in h_trades)
        return wr, pts, len(h_trades)
    return 50.0, 0.0, 0


def allocate_contracts(total_micro_equiv, weight):
    """將分配到的微台當量 (1 口小台 = 5 口微台) 轉換為小台 + 微台口數"""
    micro_total = max(1, int(round(total_micro_equiv * weight)))
    mini = micro_total // 5
    micro = micro_total % 5
    parts = []
    if mini > 0:
        parts.append(f"{mini}口小台")
    if micro > 0:
        parts.append(f"{micro}口微台")
    return " + ".join(parts), micro_total * 10


def build_allocation_advice(strats_dict, capital=1_000_000, total_micro_equiv=15):
    """
    capital: 總本金 (預設 100 萬)
    total_micro_equiv: 總曝險口數 (15 口微台 = 3 口小台 = NT$150/點)
    規則: 選出 2019–2025 歷年勝率最高且『不同家族』的兩支策略，
          依 2019–2025 歷年勝率動態調整口數比例 (上限 75% / 下限 25%)
    """
    family_map = {
        "E-12-1 Pro v3": "E12",
        "E-12-1 Optimized": "E12",
        "WTX_WantGoo 歸原": "WG",
        "TXF_4 (20MA趨勢)": "TXF_BAND",
        "TXF_5 (歸原雙向)": "TXF_BAND",
    }

    scored = []
    for name, r in strats_dict.items():
        wr, pts, cnt = calc_hist_stats_2019_2025(r["all_trades"])
        score = wr + (1.0 if pts > 0 else -1.0) * min(abs(pts) / 10000.0, 2.0)
        scored.append({
            "name": name, "family": family_map[name],
            "wr": wr, "pts": pts, "cnt": cnt, "score": score
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    pick1 = scored[0]
    pick2 = next((s for s in scored[1:] if s["family"] != pick1["family"]), scored[1])

    wr_sum = pick1["wr"] + pick2["wr"]
    w1 = (pick1["wr"] / wr_sum) if wr_sum > 0 else 0.5
    w1 = max(0.25, min(0.75, w1))
    w2 = 1.0 - w1

    c1_str, pt_val1 = allocate_contracts(total_micro_equiv, w1)
    c2_str, pt_val2 = allocate_contracts(total_micro_equiv, w2)

    lines = [
        "━━━━━━━━━━━━━━",
        f"💰 資產配置建議 (本金 {capital/10000:.0f} 萬 | 雙策略上限)",
        f"總曝險設定: {total_micro_equiv/5:.1f} 口小台當量 (NT$ {total_micro_equiv*10}/點)",
        f"依據: 2019–2025 歷年勝率動態加權",
        f"1️⃣ {pick1['name']} ({w1*100:.0f}%)",
        f"   2019-2025 勝率: {pick1['wr']:.1f}% ({pick1['cnt']}筆 / {pick1['pts']:+,.0f}點)",
        f"   建議口數: {c1_str} (NT$ {pt_val1}/點)",
        f"2️⃣ {pick2['name']} ({w2*100:.0f}%)",
        f"   2019-2025 勝率: {pick2['wr']:.1f}% ({pick2['cnt']}筆 / {pick2['pts']:+,.0f}點)",
        f"   建議口數: {c2_str} (NT$ {pt_val2}/點)",
    ]
    return "\n".join(lines)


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

    r_pro = run_e12_strategy(df, "PROV3")
    r_opt = run_e12_strategy(df, "OPT")
    r_wg  = run_wantgoo_strategy(df)
    r_t4  = run_txf_band_strategy(df, "TXF4")
    r_t5  = run_txf_band_strategy(df, "TXF5")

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
            st = f"【多單在倉】進 {r['order_price']:,.1f} (未實現 {r['close'] - r['order_price']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單在倉】進 {r['order_price']:,.1f} (未實現 {r['order_price'] - r['close']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        else:
            gate = f"✅ 實體 {r['next_dif']:.0f}≥{r['next_body_min']:.0f}" if r["can_enter_next"] else f"⏸ 實體 {r['next_dif']:.0f}<{r['next_body_min']:.0f} (觀望)"
            st = (
                f"【空手】{gate}\n"
                f"▸ 多突 {r['next_long']:,.1f} (損 {r['l_sl']:,.1f} / 利 {r['l_tp']:,.1f})\n"
                f"▸ 空跌 {r['next_short']:,.1f} (損 {r['s_sl']:,.1f} / 利 {r['s_tp']:,.1f})"
            )
        return f"■ {title}\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_wg(r):
        if r["pst"] == 1:
            st = f"【多單在倉】進 {r['order_price']:,.1f} (未實現 {r['close'] - r['order_price']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單在倉】進 {r['order_price']:,.1f} (未實現 {r['order_price'] - r['close']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        else:
            l_note = " (前筆同向暫禁)" if r["last_dir"] == 1 else ""
            s_note = " (前筆同向暫禁)" if r["last_dir"] == -1 else ""
            st = (
                f"【空手等待訊號】\n"
                f"▸ 多軌 {r['next_long']:,.1f}{l_note} (損 {r['l_sl']:,.1f} / 利 {r['l_tp']:,.1f})\n"
                f"▸ 空軌 {r['next_short']:,.1f}{s_note} (損 {r['s_sl']:,.1f} / 利 {r['s_tp']:,.1f})"
            )
        return f"■ 策略三：WTX_WantGoo 歸原\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    def fmt_band(title, r):
        if r["pst"] == 1:
            st = f"【多單在倉】進 {r['order_price']:,.1f} (未實現 {r['close'] - r['order_price']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單在倉】進 {r['order_price']:,.1f} (未實現 {r['order_price'] - r['close']:+.1f}點)\n停損 {r['sl']:,.1f} | 停利 {r['tp']:,.1f}"
        else:
            ma_str = f" | 20MA {r['ma_val']:,.1f}" if r["ma_val"] is not None else ""
            st = (
                f"【空手 (收盤確認制)】\n"
                f"多軌 {r['long_ref']:,.1f} | 空軌 {r['short_ref']:,.1f}{ma_str}\n"
                f"進場後固定 損 -{r['sl_pts']:.0f} / 利 +{r['tp_pts']:.0f} 點"
            )
        return f"■ {title}\n{fmt_today(r)}{st}\n今年: {r['tot_pts']:+,.1f}點 ({r['trades']}筆)\n"

    advice_txt = build_allocation_advice(
        {
            "E-12-1 Pro v3": r_pro,
            "E-12-1 Optimized": r_opt,
            "WTX_WantGoo 歸原": r_wg,
            "TXF_4 (20MA趨勢)": r_t4,
            "TXF_5 (歸原雙向)": r_t5,
        },
        capital=1_000_000,
        total_micro_equiv=15,
    )

    title_prefix = "🧪【週日測試推播】\n" if is_sunday else ""
    msg_text = (
        f"{title_prefix}"
        f"📊 台指期 五策略整合日報 ({dt_str})\n"
        f"最新收盤: {r_pro['close']:,.1f} | 20日ATR: {r_pro['atr']:,.1f}\n"
        f"━━━━━━━━━━━━━━\n"
        f"{fmt_e12('策略一：E-12-1 Pro v3', r_pro)}\n"
        f"{fmt_e12('策略二：E-12-1 Optimized', r_opt)}\n"
        f"{fmt_wg(r_wg)}\n"
        f"{fmt_band('策略四：TXF_4 (20MA趨勢)', r_t4)}\n"
        f"{fmt_band('策略五：TXF_5 (歸原雙向)', r_t5)}\n"
        f"{advice_txt}"
    )
    print(msg_text)
    send_line_push(msg_text)

    if not is_sunday:
        with open(record_file, "w", encoding="utf-8") as f:
            f.write(dt_str)