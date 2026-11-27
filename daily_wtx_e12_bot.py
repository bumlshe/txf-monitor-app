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

def run_strategy(df, mode="PROV3", init_cap=200000.0, pt_val=50):
    max_dt = df["Date"].max()
    sim_start = max(df[df["Date"] >= pd.Timestamp(f"{max_dt.year}-01-01")].index[0], 22)
    pst = 0; order_price = 0.0; sl_p = 0.0; emg_p = 0.0; tp_p = 0.0; hi_p = 0.0; lo_p = 0.0
    trades = []; cap = init_cap

    for num in range(sim_start, len(df)):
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
            ex = None
            if is_settle: ex = c
            elif mode == "PROV3":
                if o <= eff_sl: ex = o
                elif l <= eff_sl: ex = eff_sl
                elif o >= tp_p: ex = o
                elif h >= tp_p: ex = tp_p
            else:
                if o >= tp_p: ex = o
                elif h >= tp_p: ex = tp_p
                elif o <= emg_p: ex = o
                elif l <= emg_p: ex = emg_p
                elif o <= eff_sl: ex = o
                elif c <= eff_sl: ex = c
            if ex is not None:
                pts = (ex - order_price) - 2
                cap += pts * pt_val; trades.append(pts); pst = 0; exited = True

        elif pst == -1:
            lo_p = min(lo_p, l)
            be_mult, be_lock = (1.5, 50) if mode == "PROV3" else (1.6, 20)
            eff_sl = min(sl_p, order_price - be_lock) if (order_price - lo_p >= be_mult * atr) else sl_p
            ex = None
            if is_settle: ex = c
            elif mode == "PROV3":
                if o >= eff_sl: ex = o
                elif h >= eff_sl: ex = eff_sl
                elif o <= tp_p: ex = o
                elif l <= tp_p: ex = tp_p
            else:
                if o <= tp_p: ex = o
                elif l <= tp_p: ex = tp_p
                elif o >= emg_p: ex = o
                elif h >= emg_p: ex = emg_p
                elif o >= eff_sl: ex = o
                elif c >= eff_sl: ex = c
            if ex is not None:
                pts = (order_price - ex) - 2
                cap += pts * pt_val; trades.append(pts); pst = 0; exited = True

        if pst == 0 and not exited and dif >= body_min:
            if o > long_val: pst, order_price = 1, o
            elif h > long_val > o: pst, order_price = 1, long_val
            if pst == 1:
                hi_p = order_price
                if mode == "PROV3":
                    sl_p = order_price - min(atr * 1.3, 250, order_price * 0.025)
                    tp_p = order_price + 2500
                else:
                    sl_p = order_price - min(atr * 1.0, order_price * 0.015)
                    emg_p = order_price * 0.98
                    tp_p = order_price + min(atr * 6.5, order_price * 0.075)
            elif o < shot_val: pst, order_price = -1, o
            elif l < shot_val < o: pst, order_price = -1, shot_val
            if pst == -1:
                lo_p = order_price
                if mode == "PROV3":
                    sl_p = order_price + min(atr * 1.0, order_price * 0.025)
                    tp_p = order_price - min(300, atr * 2.0)
                else:
                    sl_p = order_price + min(atr * 0.8, order_price * 0.01)
                    emg_p = order_price * 1.014
                    tp_p = order_price - min(atr * 1.5, order_price * 0.02)

            if pst != 0:
                ex = None
                if pst == 1:
                    if mode == "PROV3" and l <= sl_p: ex = sl_p
                    elif mode != "PROV3" and l <= emg_p: ex = emg_p
                    elif mode != "PROV3" and c <= sl_p: ex = c
                    elif h >= tp_p: ex = tp_p
                else:
                    if mode == "PROV3" and h >= sl_p: ex = sl_p
                    elif mode != "PROV3" and h >= emg_p: ex = emg_p
                    elif mode != "PROV3" and c >= sl_p: ex = c
                    elif l <= tp_p: ex = tp_p
                if ex is not None:
                    pts = ((ex - order_price) * pst) - 2
                    cap += pts * pt_val; trades.append(pts); pst = 0

    last_c = df.iloc[-1]["Close"]
    last_atr = df.iloc[-1]["ATR"]
    prev_row = df.iloc[-2]
    next_long = (prev_row["High"] + last_c) / 2 + (-80 if mode == "PROV3" else -40)
    next_short = (prev_row["Low"] + last_c) / 2 + (400 if mode == "PROV3" else 350)
    return {
        "pst": pst, "order_price": order_price, "sl": sl_p, "tp": tp_p,
        "next_long": next_long, "next_short": next_short,
        "tot_pts": sum(trades), "trades": len(trades), "atr": last_atr, "close": last_c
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
        if r["pst"] == 1:
            st = f"【多單在倉】\n進場: {r['order_price']:,.1f}\n停損: {r['sl']:,.1f} | 停利: {r['tp']:,.1f}"
        elif r["pst"] == -1:
            st = f"【空單在倉】\n進場: {r['order_price']:,.1f}\n停損: {r['sl']:,.1f} | 停利: {r['tp']:,.1f}"
        else:
            st = f"【空手等待訊號】\n明日多方突破: {r['next_long']:,.1f}\n明日空方跌破: {r['next_short']:,.1f}"
        return f"■ {title}\n{st}\n今年累計: {r['tot_pts']:+,.1f} 點 ({r['trades']}筆)\n"

    msg_text = (
        f"📊 台指期 E-12-1 策略日報 ({dt_str})\n"
        f"最新收盤: {r_pro['close']:,.1f} | 20日ATR: {r_pro['atr']:,.1f}\n"
        f"━━━━━━━━━━━━━━\n"
        f"{fmt('策略二：Pro v3 (雙封頂)', r_pro)}\n"
        f"{fmt('策略一：Optimized (百分比)', r_opt)}"
    )
    print(msg_text)
    send_line_push(msg_text)