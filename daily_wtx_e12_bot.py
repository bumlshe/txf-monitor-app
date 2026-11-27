import os
import requests
import pandas as pd
import numpy as np

LINE_CHANNEL_TOKEN = os.environ.get("LINE_CHANNEL_TOKEN", "").strip()
LINE_USER_ID       = os.environ.get("LINE_USER_ID", "").strip()


def fetch_wtx_data():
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


def prep_indicators(df):
    df = df.copy()
    df["TR"] = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = df["TR"].rolling(20).mean()
    df["Is_Settlement"] = (df["Date"].dt.weekday == 2) & (df["Date"].dt.day.between(15, 21))
    return df


def calc_risk_levels(mode, entry_price, atr_val, direction):
    """根據進場價與 ATR 計算精確的停損價、停利價與點數幅度"""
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


def run_strategy(df, mode="PROV3", init_cap=200000.0, pt_val=50):
    max_dt = df["Date"].max()
    sim_start = max(df[df["Date"] >= pd.Timestamp(f"{max_dt.year}-01-01")].index[0], 22)
    pst = 0; order_price = 0.0; order_date = None
    sl_p = 0.0; emg_p = 0.0; tp_p = 0.0; hi_p = 0.0; lo_p = 0.0
    trades = []; cap = init_cap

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
                cap += pts * pt_val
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
                cap += pts * pt_val
                trades.append({"Dir": "空單", "Entry": order_price, "ExitDate": curr_date, "Exit": ex, "Pts": pts, "Type": ex_type})
                pst = 0; exited = True

        if pst == 0 and not exited and dif >= body_min:
            if o > long_val: pst, order_date, order_price = 1, curr_date, o
            elif h > long_val > o: pst, order_date, order_price = 1, curr_date, long_val
            if pst == 1:
                hi_p = order_price
                sl_p, tp_p, _, _ = calc_risk_levels(mode, order_price, atr, "Long")
                emg_p = order_price * 0.98
            elif o < shot_val: pst, order_date, order_price = -1, curr_date, o
            elif l < shot_val < o: pst, order_date, order_price = -1, curr_date, shot_val
            if pst == -1:
                lo_p = order_price
                sl_p, tp_p, _, _ = calc_risk_levels(mode, order_price, atr, "Short")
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
                    cap += pts * pt_val
                    trades.append({
                        "Dir": "多單" if pst == 1 else "空單",
                        "Entry": order_price, "ExitDate": curr_date, "Exit": ex, "Pts": pts, "Type": ex_type
                    })
                    pst = 0

    # --- 計算下一個交易日的突破價、實體門檻狀態，以及若進場的預估停損/停利 ---
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2]
    last_c = last_row["Close"]
    last_atr = last_row["ATR"]

    # 明日進場時看的是「今日(last_row)」的實體大小
    next_dif = abs(last_row["Close"] - last_row["Open"])
    next_body_min = 100.0 if mode == "PROV3" else max(80.0, last_c * 0.0025)
    can_enter_next = next_dif >= next_body_min

    next_long = (prev_row["High"] + last_c) / 2 + (-80 if mode == "PROV3" else -40)
    next_short = (prev_row["Low"] + last_c) / 2 + (400 if mode == "PROV3" else 350)

    l_sl, l_tp, l_sl_pts, l_tp_pts = calc_risk_levels(mode, next_long, last_atr, "Long")
    s_sl, s_tp, s_sl_pts, s_tp_pts = calc_risk_levels(mode, next_short, last_atr, "Short")

    # 檢查最新交易日當天是否有平倉紀錄
    today_closed = [t for t in trades if t["ExitDate"] == max_dt]

    return {
        "pst": pst, "order_price": order_price, "sl": sl_p, "tp": tp_p,
        "next_long": next_long, "l_sl": l_sl, "l_tp": l_tp, "l_sl_pts": l_sl_pts, "l_tp_pts": l_tp_pts,
        "next_short": next_short, "s_sl": s_sl, "s_tp": s_tp, "s_sl_pts": s_sl_pts, "s_tp_pts": s_tp_pts,
        "can_enter_next": can_enter_next, "next_dif": next_dif, "next_body_min": next_body_min,
        "today_closed": today_closed,
        "tot_pts": sum(t["Pts"] for t in trades), "trades": len(trades),
        "atr": last_atr, "close": last_c
    }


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
    r_pro = run_strategy(df, "PROV3")
    r_opt = run_strategy(df, "OPT")

    def fmt(title, r):
        # 若今日有平倉交易，先顯示當日成交明細
        today_txt = ""
        if r["today_closed"]:
            lines = [
                f"  ★ 今日平倉({t['Dir']}): 進 {t['Entry']:,.1f} → 出 {t['Exit']:,.1f} ({t['Pts']:+.1f}點 / {t['Type']})"
                for t in r["today_closed"]
            ]
            today_txt = "\n".join(lines) + "\n"

        if r["pst"] == 1:
            st = (
                f"【多單在倉】\n"
                f"進場價: {r['order_price']:,.1f} (未實現 {r['close'] - r['order_price']:+.1f}點)\n"
                f"停損價: {r['sl']:,.1f} | 停利價: {r['tp']:,.1f}"
            )
        elif r["pst"] == -1:
            st = (
                f"【空單在倉】\n"
                f"進場價: {r['order_price']:,.1f} (未實現 {r['order_price'] - r['close']:+.1f}點)\n"
                f"停損價: {r['sl']:,.1f} | 停利價: {r['tp']:,.1f}"
            )
        else:
            gate_str = (
                f"✅ 實體 {r['next_dif']:.0f}≥{r['next_body_min']:.0f} (明日可進場)"
                if r["can_enter_next"]
                else f"⏸ 實體 {r['next_dif']:.0f}<{r['next_body_min']:.0f} (未達門檻明日觀望)"
            )
            st = (
                f"【空手等待訊號】\n"
                f"{gate_str}\n"
                f"▸ 若多單突破: {r['next_long']:,.1f}\n"
                f"   停損 {r['l_sl']:,.1f} (-{r['l_sl_pts']:.0f}) | 停利 {r['l_tp']:,.1f} (+{r['l_tp_pts']:.0f})\n"
                f"▸ 若空單跌破: {r['next_short']:,.1f}\n"
                f"   停損 {r['s_sl']:,.1f} (+{r['s_sl_pts']:.0f}) | 停利 {r['s_tp']:,.1f} (-{r['s_tp_pts']:.0f})"
            )
        return f"■ {title}\n{today_txt}{st}\n今年累計: {r['tot_pts']:+,.1f} 點 ({r['trades']}筆)\n"

    msg_text = (
        f"📊 台指期 E-12-1 策略日報 ({dt_str})\n"
        f"最新收盤: {r_pro['close']:,.1f} | 20日ATR: {r_pro['atr']:,.1f}\n"
        f"━━━━━━━━━━━━━━\n"
        f"{fmt('策略二：Pro v3 (雙封頂)', r_pro)}\n"
        f"{fmt('策略一：Optimized (百分比)', r_opt)}"
    )
    print(msg_text)
    send_line_push(msg_text)