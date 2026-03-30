from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import yfinance as yf
import pandas as pd
import numpy as np

# ── Pure-pandas indicators (no external library needed) ──────────
class ta:
    @staticmethod
    def rsi(series, length=14):
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/length, min_periods=length, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/length, min_periods=length, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, float('nan'))
        return 100 - (100 / (1 + rs))

    @staticmethod
    def ema(series, length=20):
        return series.ewm(span=length, adjust=False).mean()

    @staticmethod
    def sma(series, length=20):
        return series.rolling(window=length).mean()

    @staticmethod
    def atr(high, low, close, length=14):
        tr = (high - low).combine(
            (high - close.shift()).abs(), max
        ).combine(
            (low - close.shift()).abs(), max
        )
        return tr.ewm(alpha=1/length, adjust=False).mean()

    @staticmethod
    def bbands(series, length=20, std=2):
        mid   = series.rolling(length).mean()
        sigma = series.rolling(length).std()
        upper = mid + std * sigma
        lower = mid - std * sigma
        import pandas as pd
        result = pd.DataFrame({'upper': upper, 'mid': mid, 'lower': lower})
        return result

import json, os
from datetime import datetime

app = Flask(__name__)
CORS(app)

NSE_STOCKS = [
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries", "sector": "Energy"},
    {"symbol": "TCS.NS", "name": "TCS", "sector": "IT"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Banking"},
    {"symbol": "INFY.NS", "name": "Infosys", "sector": "IT"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank", "sector": "Banking"},
    {"symbol": "TATAMOTORS.NS", "name": "Tata Motors", "sector": "Auto"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel", "sector": "Metals"},
    {"symbol": "AXISBANK.NS", "name": "Axis Bank", "sector": "Banking"},
    {"symbol": "WIPRO.NS", "name": "Wipro", "sector": "IT"},
    {"symbol": "ONGC.NS", "name": "ONGC", "sector": "Energy"},
    {"symbol": "BPCL.NS", "name": "BPCL", "sector": "Energy"},
    {"symbol": "SAIL.NS", "name": "SAIL", "sector": "Metals"},
    {"symbol": "APOLLOTYRE.NS", "name": "Apollo Tyres", "sector": "Auto"},
    {"symbol": "MRF.NS", "name": "MRF", "sector": "Auto"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance", "sector": "Finance"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki", "sector": "Auto"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharma", "sector": "Pharma"},
    {"symbol": "NTPC.NS", "name": "NTPC", "sector": "Power"},
    {"symbol": "SBIN.NS", "name": "SBI", "sector": "Banking"},
    {"symbol": "COALINDIA.NS", "name": "Coal India", "sector": "Energy"},
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", BASE_DIR)
STRATEGIES_FILE = os.path.join(DATA_DIR, "strategies", "saved.json")
PAPER_FILE = os.path.join(DATA_DIR, "data", "paper_trades.json")
os.makedirs(os.path.join(DATA_DIR, "strategies"), exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "data"), exist_ok=True)
for f in [STRATEGIES_FILE, PAPER_FILE]:
    if not os.path.exists(f):
        json.dump([], open(f,"w"))

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stocks")
def get_stocks():
    return jsonify(NSE_STOCKS)

@app.route("/api/stock/data")
def get_stock_data():
    symbol = request.args.get("symbol","TATASTEEL.NS")
    period = request.args.get("period","3mo")
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval="1d")
        if df.empty:
            return jsonify({"error":"No data"}), 404
        df = df.reset_index()
        df.columns = [c if c=="Date" else c for c in df.columns]
        df["Date"] = df["Date"].astype(str)
        result = []
        for _, row in df.iterrows():
            result.append({"date":str(row["Date"])[:10],"open":round(float(row["Open"]),2),
                "high":round(float(row["High"]),2),"low":round(float(row["Low"]),2),
                "close":round(float(row["Close"]),2),"volume":int(row["Volume"])})
        info = ticker.info
        return jsonify({"data":result,"info":{"name":info.get("longName",symbol),
            "sector":info.get("sector","N/A"),"currentPrice":info.get("currentPrice",0)}})
    except Exception as e:
        return jsonify({"error":str(e)}), 500

@app.route("/api/backtest", methods=["POST"])
def run_backtest():
    config = request.json
    symbol = config.get("symbol","TATASTEEL.NS")
    period = config.get("period","3mo")
    capital = float(config.get("capital",2000))
    sl_pct = float(config.get("sl_pct",1.5))/100
    target_mult = float(config.get("target_mult",2.0))
    rsi_entry = float(config.get("rsi_entry",55))
    volume_mult = float(config.get("volume_mult",1.5))
    use_vwap = config.get("use_vwap",True)
    use_rsi = config.get("use_rsi",True)
    use_volume = config.get("use_volume",True)
    strategy_type = config.get("strategy_type","ORB")
    max_trades = int(config.get("max_trades_day",2))

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval="1d")
        if df.empty:
            return jsonify({"error":"No data"}), 404
        df = df.reset_index()
        df.columns = [c.lower().replace(" ","_") for c in df.columns]
        if "date" not in df.columns:
            df = df.rename(columns={df.columns[0]:"date"})

        df["rsi"] = ta.rsi(df["close"], length=14)
        df["ema20"] = ta.ema(df["close"], length=20)
        df["ema50"] = ta.ema(df["close"], length=50)
        df["vol_avg"] = df["volume"].rolling(20).mean()
        bb = ta.bbands(df["close"], length=20)
        if bb is not None:
            df["bb_upper"] = bb["upper"]
            df["bb_lower"] = bb["lower"]

        trades = []
        current_capital = capital
        equity_curve = []
        daily_count = {}

        for i in range(25, len(df)-1):
            row = df.iloc[i]
            date_key = str(row["date"])[:10]
            if daily_count.get(date_key,0) >= max_trades:
                equity_curve.append({"date":date_key,"value":round(current_capital,2)})
                continue

            if pd.isna(row.get("rsi",float("nan"))) or pd.isna(row.get("ema20",float("nan"))):
                equity_curve.append({"date":date_key,"value":round(current_capital,2)})
                continue

            signal = False
            direction = "LONG"

            if strategy_type == "ORB":
                prev = df.iloc[i-1]
                vwap_ok = (not use_vwap) or (row["close"] > row["ema20"])
                rsi_ok = (not use_rsi) or (row["rsi"] > rsi_entry)
                vol_ok = (not use_volume) or (not pd.isna(row["vol_avg"]) and row["volume"] > row["vol_avg"] * volume_mult)
                if row["close"] > prev["high"] and vwap_ok and rsi_ok and vol_ok:
                    signal = True; direction = "LONG"
                elif row["close"] < prev["low"] and (not use_vwap or row["close"] < row["ema20"]) and vol_ok:
                    signal = True; direction = "SHORT"

            elif strategy_type == "RSI_MOMENTUM":
                prev_rsi = df.iloc[i-1]["rsi"]
                if not pd.isna(prev_rsi) and prev_rsi < rsi_entry <= row["rsi"] and row["ema20"] > row["ema50"]:
                    signal = True; direction = "LONG"

            elif strategy_type == "BOLLINGER":
                if "bb_lower" in df.columns and not pd.isna(row.get("bb_lower",float("nan"))):
                    if row["close"] <= row["bb_lower"]*1.01 and row["ema20"] > row["ema50"]:
                        signal = True; direction = "LONG"

            elif strategy_type == "EMA_CROSS":
                prev = df.iloc[i-1]
                if not pd.isna(prev["ema20"]) and not pd.isna(prev["ema50"]):
                    if prev["ema20"] < prev["ema50"] and row["ema20"] >= row["ema50"]:
                        signal = True; direction = "LONG"

            elif strategy_type == "SUPERTREND":
                if row["close"] > row["ema20"] > row["ema50"] and 40 < row["rsi"] < 70:
                    vol_ok = not pd.isna(row["vol_avg"]) and row["volume"] > row["vol_avg"]
                    if vol_ok: signal = True; direction = "LONG"

            elif strategy_type == "CUSTOM":
                conds = config.get("conditions",[])
                vals = {"RSI":row["rsi"],"EMA20":row["ema20"],"EMA50":row["ema50"],
                        "CLOSE":row["close"],"VOLUME":row["volume"],"VOL_AVG":row.get("vol_avg",0)}
                results = []
                for c in conds:
                    cv = vals.get(c.get("indicator",""),0)
                    v = float(c.get("value",0))
                    op = c.get("operator",">")
                    if not pd.isna(cv):
                        results.append((op==">" and cv>v) or (op=="<" and cv<v) or
                                       (op==">=" and cv>=v) or (op=="<=" and cv<=v))
                if results and all(results): signal = True; direction = "LONG"

            if signal:
                ep = row["close"]
                if direction=="LONG":
                    sl = ep*(1-sl_pct); tgt = ep+(ep-sl)*target_mult
                else:
                    sl = ep*(1+sl_pct); tgt = ep-(sl-ep)*target_mult
                shares = max(1, int(current_capital*0.95/ep))
                future = df.iloc[i+1:min(i+8,len(df))]["close"].tolist()
                outcome = "SL_HIT"; xp = sl
                for fp in future:
                    if direction=="LONG":
                        if fp>=tgt: outcome="TARGET_HIT"; xp=tgt; break
                        elif fp<=sl: break
                    else:
                        if fp<=tgt: outcome="TARGET_HIT"; xp=tgt; break
                        elif fp>=sl: break
                pnl = (xp-ep)*shares if direction=="LONG" else (ep-xp)*shares
                current_capital += pnl
                daily_count[date_key] = daily_count.get(date_key,0)+1
                trades.append({"date":date_key,"direction":direction,
                    "entry":round(ep,2),"exit":round(xp,2),"sl":round(sl,2),
                    "target":round(tgt,2),"shares":shares,"pnl":round(pnl,2),
                    "outcome":outcome,"capital_after":round(current_capital,2)})
            equity_curve.append({"date":date_key,"value":round(current_capital,2)})

        if not trades:
            return jsonify({"error":"No trades generated. Try adjusting parameters.","trades":[],"metrics":{}})

        wins = [t for t in trades if t["outcome"]=="TARGET_HIT"]
        losses = [t for t in trades if t["outcome"]=="SL_HIT"]
        wr = len(wins)/len(trades)*100 if trades else 0
        total_pnl = sum(t["pnl"] for t in trades)
        avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
        avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0
        peak = capital; max_dd = 0
        for e in [x["value"] for x in equity_curve]:
            if e > peak: peak = e
            dd = (peak-e)/peak*100
            if dd > max_dd: max_dd = dd
        rets = pd.Series([x["value"] for x in equity_curve]).pct_change().dropna()
        sharpe = float(rets.mean()/rets.std()*np.sqrt(252)) if rets.std()>0 else 0

        return jsonify({
            "trades": trades[-60:],
            "metrics": {
                "total_trades": len(trades), "wins": len(wins), "losses": len(losses),
                "win_rate": round(wr,1), "total_pnl": round(total_pnl,2),
                "total_return_pct": round((current_capital-capital)/capital*100,2),
                "avg_win": round(float(avg_win),2), "avg_loss": round(float(avg_loss),2),
                "max_drawdown": round(max_dd,2), "sharpe_ratio": round(sharpe,2),
                "final_capital": round(current_capital,2),
                "rr_ratio": round(abs(float(avg_win)/float(avg_loss)),2) if avg_loss!=0 else 0,
                "go_live_ready": wr>=55 and max_dd<=20 and sharpe>=1.0
            },
            "equity_curve": equity_curve
        })
    except Exception as e:
        import traceback
        return jsonify({"error":str(e),"trace":traceback.format_exc()}), 500

@app.route("/api/screener", methods=["POST"])
def run_screener():
    config = request.json
    conditions = config.get("conditions",[])
    stocks = config.get("stocks",[s["symbol"] for s in NSE_STOCKS[:15]])
    results = []
    for sym in stocks[:15]:
        try:
            df = yf.Ticker(sym).history(period="1mo",interval="1d")
            if df.empty or len(df)<20: continue
            df.columns = [c.lower() for c in df.columns]
            df["rsi"] = ta.rsi(df["close"],length=14)
            df["ema20"] = ta.ema(df["close"],length=20)
            df["ema50"] = ta.ema(df["close"],length=50)
            df["vol_avg"] = df["volume"].rolling(20).mean()
            row = df.iloc[-1]
            prev = df.iloc[-2]
            if pd.isna(row["rsi"]): continue
            chg = (row["close"]-prev["close"])/prev["close"]*100
            info = next((s for s in NSE_STOCKS if s["symbol"]==sym),{"name":sym,"sector":"N/A"})
            m = {"symbol":sym.replace(".NS",""),"name":info["name"],"sector":info["sector"],
                "price":round(row["close"],2),"change_pct":round(chg,2),
                "rsi":round(row["rsi"],1) if not pd.isna(row["rsi"]) else 50,
                "volume":int(row["volume"]),
                "vol_ratio":round(row["volume"]/row["vol_avg"],2) if not pd.isna(row["vol_avg"]) and row["vol_avg"]>0 else 1,
                "above_ema20":bool(row["close"]>row["ema20"]) if not pd.isna(row["ema20"]) else False,
                "passes":True}
            for c in conditions:
                cv_map={"RSI":m["rsi"],"PRICE":m["price"],"VOLUME_RATIO":m["vol_ratio"],"CHANGE_PCT":m["change_pct"]}
                cv = cv_map.get(c.get("indicator",""),0)
                v = float(c.get("value",0)); op = c.get("operator",">")
                if not ((op==">" and cv>v) or (op=="<" and cv<v) or (op==">=" and cv>=v) or (op=="<=" and cv<=v)):
                    m["passes"] = False; break
            if m["passes"]: results.append(m)
        except: continue
    results.sort(key=lambda x:x["vol_ratio"],reverse=True)
    return jsonify({"results":results,"total":len(results)})

@app.route("/api/strategies",methods=["GET"])
def get_strategies():
    try: return jsonify(json.load(open(STRATEGIES_FILE)))
    except: return jsonify([])

@app.route("/api/strategies",methods=["POST"])
def save_strategy():
    s = request.json
    s["id"] = datetime.now().strftime("%Y%m%d%H%M%S")
    s["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    try: strategies = json.load(open(STRATEGIES_FILE))
    except: strategies = []
    strategies.append(s)
    json.dump(strategies,open(STRATEGIES_FILE,"w"),indent=2)
    return jsonify({"success":True,"id":s["id"]})

@app.route("/api/paper/trades",methods=["GET"])
def get_paper_trades():
    try: return jsonify(json.load(open(PAPER_FILE)))
    except: return jsonify([])

@app.route("/api/paper/trades",methods=["POST"])
def add_paper_trade():
    t = request.json
    t["id"] = datetime.now().strftime("%Y%m%d%H%M%S%f")
    t["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try: trades = json.load(open(PAPER_FILE))
    except: trades = []
    trades.append(t)
    json.dump(trades,open(PAPER_FILE,"w"),indent=2)
    return jsonify({"success":True})

if __name__=="__main__":
    app.run(debug=True,port=5000)


# ── CHARTINK IMPORT ──────────────────────────────────────────────
import requests as req_lib
from bs4 import BeautifulSoup
import re

CHARTINK_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-IN,en;q=0.9',
    'Referer': 'https://chartink.com/',
}

def parse_scan_clause(clause):
    """
    Parse a Chartink scan_clause string into structured conditions.
    Example: "( {cash} ( latest ema ( 14 ) > latest ema ( 28 ) and latest rsi ( 14 ) > 55 ) )"
    Returns list of condition dicts.
    """
    conditions = []
    if not clause:
        return conditions

    # Clean up
    clause = clause.strip().lower()
    # Remove outer group wrapper
    clause = re.sub(r'^\(\s*\{[^}]+\}\s*', '', clause)
    clause = re.sub(r'\)\s*$', '', clause)
    clause = clause.strip().strip('(').strip(')')

    # Split by 'and' / 'or' at top level
    # Simple split — good enough for most screeners
    parts = re.split(r'\s+and\s+|\s+or\s+', clause)

    for part in parts:
        part = part.strip().strip('()')
        if not part:
            continue
        cond = parse_single_condition(part.strip())
        if cond:
            conditions.append(cond)

    return conditions

def parse_single_condition(expr):
    """
    Parse one condition like:
      'latest ema ( 14 ) > latest ema ( 28 )'
      '1 day ago close > 100'
      '[0] 15 minute close crossed above [1] 15 minute high'
    Returns a dict with tf, ind, op, rhsType, rhsVal/rhsTf/rhsInd
    """
    if not expr:
        return None

    # Operator map — longest first to avoid partial matches
    op_map = [
        ('crossed above',   'Crossed above'),
        ('crossed below',   'Crossed below'),
        ('>=',              'Greater than or equal'),
        ('<=',              'Less than or equal'),
        ('>',               'Greater than'),
        ('<',               'Less than'),
        ('=',               'Equal to'),
        (' above ',         'Is above'),
        (' below ',         'Is below'),
    ]

    found_op = None
    found_op_label = None
    split_pos = -1

    for op_raw, op_label in op_map:
        idx = expr.find(op_raw)
        if idx >= 0:
            found_op = op_raw
            found_op_label = op_label
            split_pos = idx
            break

    if not found_op:
        return None

    lhs_raw = expr[:split_pos].strip()
    rhs_raw = expr[split_pos + len(found_op):].strip()

    lhs_tf, lhs_ind = extract_tf_and_ind(lhs_raw)
    rhs_tf, rhs_ind, rhs_num = extract_rhs(rhs_raw)

    result = {
        'tf': lhs_tf,
        'ind': lhs_ind,
        'op': found_op_label,
    }
    if rhs_num is not None:
        result['rhsType'] = 'number'
        result['rhsVal'] = str(rhs_num)
    else:
        result['rhsType'] = 'indicator'
        result['rhsTf'] = rhs_tf
        result['rhsInd'] = rhs_ind

    return result

TF_PERIOD_MAP = {
    'weekly':   'Weekly',
    'monthly':  'Monthly',
    'daily':    'Daily',
    '1 day ago': 'Daily',
    '2 days ago': 'Daily',
    '1 minute': '1 minute', '2 minute': '2 minute', '3 minute': '3 minute',
    '5 minute': '5 minute', '10 minute': '10 minute', '15 minute': '15 minute',
    '30 minute': '30 minute', '1 hour': '1 hour', '4 hour': '4 hour',
}

IND_MAP = {
    'close': 'Close', 'open': 'Open', 'high': 'High', 'low': 'Low',
    'volume': 'Volume', 'vwap': 'VWAP',
    'ema': 'EMA', 'sma': 'SMA', 'rsi': 'RSI',
    'macd': 'MACD', 'atr': 'ATR', 'cci': 'CCI',
    'supertrend': 'Supertrend',
    'bb_upper': 'Bollinger Upper', 'bb_lower': 'Bollinger Lower',
    'upper bollinger band': 'Bollinger Upper',
    'lower bollinger band': 'Bollinger Lower',
}

def extract_tf_and_ind(raw):
    """Extract timeframe string and indicator name from LHS like 'latest ema ( 14 )'"""
    raw = raw.strip()
    offset = '0'
    period = 'Daily'

    # Check for bracket offset: [0], [-1], [=1] etc
    m_bracket = re.match(r'^\[([^\]]+)\]\s*(.+)', raw)
    if m_bracket:
        offset = m_bracket.group(1).strip()
        raw = m_bracket.group(2).strip()

    # Check for "latest" / "1 day ago" / "N days ago"
    if raw.startswith('latest '):
        offset = '0'; period = 'Daily'
        raw = raw[7:]
    elif raw.startswith('1 day ago '):
        offset = '-1'; period = 'Daily'
        raw = raw[10:]
    elif m := re.match(r'^(\d+) days? ago (.+)', raw):
        offset = '-' + m.group(1); period = 'Daily'
        raw = m.group(2)

    # Check for intraday timeframe prefix like "15 minute" or "1 hour"
    for tf_key, tf_val in TF_PERIOD_MAP.items():
        if raw.startswith(tf_key + ' '):
            period = tf_val
            raw = raw[len(tf_key):].strip()
            break

    ind = normalise_indicator(raw.strip())
    return build_tf_str(offset, period), ind

def build_tf_str(offset, period):
    """Convert offset + period back to tf string like '[0] 15 minute'"""
    if period == 'Daily':
        if offset in ('0', '', 'latest'): return 'Daily'
        if offset == '-1': return '1 day ago'
        if offset == '-2': return '2 days ago'
        return f'[{offset}] Daily'
    return f'[{offset}] {period}'

def extract_rhs(raw):
    """Return (tf, ind, number) — number is None if it's an indicator comparison"""
    raw = raw.strip()
    # Pure number?
    try:
        return None, None, float(raw)
    except ValueError:
        pass
    tf, ind = extract_tf_and_ind(raw)
    return tf, ind, None

def normalise_indicator(raw):
    """Turn 'ema ( 14 )' → 'EMA(14)', 'rsi ( 14 )' → 'RSI(14)', 'close' → 'Close'"""
    raw = raw.strip().rstrip(')')  # clean trailing partial parens
    # indicator ( period ) — with or without closing paren
    m = re.match(r'^(\w+)\s*\(\s*(\d+)\s*\)?', raw)
    if m:
        name = m.group(1).lower()
        period = m.group(2)
        name_map = {'ema':'EMA','sma':'SMA','rsi':'RSI','atr':'ATR','cci':'CCI','macd':'MACD','stochastic':'Stochastic %K','bbands':'Bollinger'}
        return name_map.get(name, name.upper()) + f'({period})'
    # plain indicator
    clean = raw.strip().rstrip('(').strip()
    return IND_MAP.get(clean.lower(), clean.title())

@app.route('/api/chartink/import', methods=['POST'])
def chartink_import():
    data = request.json
    url = data.get('url', '').strip()

    if not url:
        return jsonify({'error': 'No URL provided'}), 400

    # Normalise URL
    if not url.startswith('http'):
        url = 'https://chartink.com/screener/' + url

    try:
        resp = req_lib.get(url, headers=CHARTINK_HEADERS, timeout=12)
        if resp.status_code != 200:
            return jsonify({'error': f'Chartink returned HTTP {resp.status_code}. Make sure the screener is public.'}), 400

        soup = BeautifulSoup(resp.text, 'html.parser')

        # Try multiple ways to extract conditions
        scan_clause = None
        screener_name = ''
        screener_desc = ''

        # 1. Textarea with class code-input or similar
        for sel in ['textarea.code-input', 'textarea#scan_clause', 'textarea[name=scan_clause]', 'textarea']:
            el = soup.select_one(sel)
            if el and len(el.get_text(strip=True)) > 5:
                scan_clause = el.get_text(strip=True)
                break

        # 2. Hidden input
        if not scan_clause:
            for sel in ['input[name=scan_clause]', 'input#scan_clause']:
                el = soup.select_one(sel)
                if el and el.get('value'):
                    scan_clause = el['value']
                    break

        # 3. JavaScript variable
        if not scan_clause:
            for script in soup.find_all('script'):
                txt = script.string or ''
                m = re.search(r'scan_clause\s*[=:]\s*["\'](.+?)["\']', txt, re.DOTALL)
                if m:
                    scan_clause = m.group(1)
                    break
                # Also try JSON format
                m2 = re.search(r'"scan_clause"\s*:\s*"(.+?)"', txt)
                if m2:
                    scan_clause = m2.group(1)
                    break

        # 4. Data attribute
        if not scan_clause:
            el = soup.select_one('[data-scan-clause]')
            if el:
                scan_clause = el['data-scan-clause']

        # Get screener name
        title_el = soup.select_one('h1, h2, .screener-name, title')
        if title_el:
            screener_name = title_el.get_text(strip=True).replace(' - Chartink', '').replace('Chartink', '').strip()

        desc_el = soup.select_one('.screener-description, .description, meta[name=description]')
        if desc_el:
            screener_desc = desc_el.get('content', '') or desc_el.get_text(strip=True)

        if not scan_clause:
            # Return the raw HTML snippet so we can debug
            return jsonify({
                'error': 'Could not find conditions in this screener. Make sure it is a public screener URL.',
                'hint': 'Try a public screener like: chartink.com/screener/simple-momentum-stocks',
                'url': url,
            }), 400

        # Parse conditions
        conditions = parse_scan_clause(scan_clause)

        return jsonify({
            'success': True,
            'name': screener_name or 'Imported from Chartink',
            'description': screener_desc,
            'raw_clause': scan_clause,
            'conditions': conditions,
            'count': len(conditions),
            'url': url,
        })

    except req_lib.exceptions.ConnectionError:
        return jsonify({'error': 'Cannot reach Chartink. Check your internet connection.'}), 500
    except req_lib.exceptions.Timeout:
        return jsonify({'error': 'Chartink took too long to respond. Try again.'}), 500
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


# ══════════════════════════════════════════════
# FYERS INTEGRATION
# ══════════════════════════════════════════════
from fyers_apiv3 import fyersModel
from fyers_apiv3.FyersWebsocket import data_ws
import threading, webbrowser

FYERS_APP_ID   = "LZ7A8FS84G-100"
FYERS_REDIRECT = os.environ.get("FYERS_REDIRECT_URL", "http://127.0.0.1:5000/fyers/callback")
FYERS_TOKEN_FILE = os.path.join(DATA_DIR, "data", "fyers_token.json")

# In-memory state
fyers_state = {
    "connected":    False,
    "access_token": None,
    "profile":      None,
    "funds":        None,
    "secret_key":   None,   # set once by user, kept in memory only
    "live_prices":  {},     # symbol -> {ltp, chg, chg_pct}
    "ws":           None,
}

def load_saved_token():
    """Load token from disk if it exists and is from today."""
    try:
        if not os.path.exists(FYERS_TOKEN_FILE):
            return False
        data = json.load(open(FYERS_TOKEN_FILE))
        if data.get("date") != datetime.now().strftime("%Y-%m-%d"):
            return False
        token = data.get("access_token")
        if not token:
            return False
        fyers_state["access_token"] = token
        fyers_state["secret_key"]   = data.get("secret_key", "")
        fyers_state["connected"]    = True
        return True
    except:
        return False

def save_token(token, secret_key):
    os.makedirs(os.path.dirname(FYERS_TOKEN_FILE), exist_ok=True)
    json.dump({
        "access_token": token,
        "secret_key":   secret_key,
        "date":         datetime.now().strftime("%Y-%m-%d"),
        "saved_at":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }, open(FYERS_TOKEN_FILE, "w"), indent=2)

def get_fyers_client():
    if not fyers_state["access_token"]:
        return None
    return fyersModel.FyersModel(
        client_id=FYERS_APP_ID,
        token=fyers_state["access_token"],
        is_async=False,
        log_path=""
    )

# Try loading saved token on startup
load_saved_token()

# ── Status ──────────────────────────────────
@app.route("/api/fyers/status")
def fyers_status():
    if not fyers_state["connected"]:
        return jsonify({"connected": False})
    try:
        fy = get_fyers_client()
        if fy:
            profile = fy.get_profile()
            if profile.get("code") == 200:
                fyers_state["profile"] = profile.get("data", {})
                funds = fy.funds()
                fyers_state["funds"] = funds.get("fund_limit", [])
        return jsonify({
            "connected":    True,
            "profile":      fyers_state["profile"],
            "funds":        fyers_state["funds"],
            "live_prices":  fyers_state["live_prices"],
        })
    except Exception as e:
        return jsonify({"connected": False, "error": str(e)})

# ── Step 1: User enters secret key → get auth URL ──
@app.route("/api/fyers/auth-url", methods=["POST"])
def fyers_auth_url():
    try:
        data = request.get_json(force=True, silent=True) or {}
        secret_key = data.get("secret_key", "").strip()
    except:
        secret_key = ""
    if not secret_key:
        return jsonify({"error": "Secret key is required"}), 400
    fyers_state["secret_key"] = secret_key
    try:
        from fyers_apiv3 import fyersModel
        session = fyersModel.SessionModel(
            client_id=FYERS_APP_ID,
            secret_key=secret_key,
            redirect_uri=FYERS_REDIRECT,
            response_type="code",
            grant_type="authorization_code"
        )
        auth_url = session.generate_authcode()
        return jsonify({"auth_url": auth_url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Step 2: Fyers redirects here with auth_code ──


@app.route("/fyers/callback")
def fyers_callback():
    auth_code = request.args.get("auth_code", "")
    if not auth_code:
        return """<html><body style="font-family:sans-serif;background:#0a0e1a;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center"><h2 style="color:#ef4444">❌ Login failed</h2><p>No auth code received from Fyers.</p><a href="/" style="color:#3b82f6">← Back to app</a></div></body></html>"""

    secret_key = fyers_state.get("secret_key", "")
    if not secret_key:
        # Try loading from saved file
        try:
            data = json.load(open(FYERS_TOKEN_FILE))
            secret_key = data.get("secret_key", "")
        except:
            pass

    if not secret_key:
        return """<html><body style="font-family:sans-serif;background:#0a0e1a;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center"><h2 style="color:#ef4444">❌ Secret key missing</h2><p>Please go back and enter your secret key first.</p><a href="/" style="color:#3b82f6">← Back to app</a></div></body></html>"""

    try:
        session = fyersModel.SessionModel(
            client_id=FYERS_APP_ID,
            secret_key=secret_key,
            redirect_uri=FYERS_REDIRECT,
            response_type="code",
            grant_type="authorization_code"
        )
        session.set_token(auth_code)
        token_resp = session.generate_token()
        access_token = token_resp.get("access_token")
        if not access_token:
            err = token_resp.get("message", "Unknown error")
            return f"""<html><body style="font-family:sans-serif;background:#0a0e1a;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
            <div style="text-align:center"><h2 style="color:#ef4444">❌ Token error</h2><p>{err}</p><a href="/" style="color:#3b82f6">← Back to app</a></div></body></html>"""

        fyers_state["access_token"] = access_token
        fyers_state["connected"]    = True
        save_token(access_token, secret_key)

        # Fetch profile immediately
        fy = get_fyers_client()
        profile = fy.get_profile()
        if profile.get("code") == 200:
            fyers_state["profile"] = profile["data"]
            name = profile["data"].get("name", "Trader")
        else:
            name = "Trader"

        return f"""<html><head><meta http-equiv="refresh" content="3;url=/"></head>
        <body style="font-family:sans-serif;background:#0a0e1a;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center">
          <div style="font-size:56px;margin-bottom:16px">✅</div>
          <h2 style="color:#10b981;margin-bottom:8px">Connected to Fyers!</h2>
          <p style="color:#9ca3af">Welcome, {name}. Redirecting to your dashboard...</p>
          <p style="color:#4b5563;font-size:13px;margin-top:8px">Token saved for today's session.</p>
        </div></body></html>"""

    except Exception as e:
        return f"""<html><body style="font-family:sans-serif;background:#0a0e1a;color:#fff;display:flex;align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center"><h2 style="color:#ef4444">❌ Error</h2><p>{str(e)}</p><a href="/" style="color:#3b82f6">← Back to app</a></div></body></html>"""

# ── Disconnect ──
@app.route("/api/fyers/disconnect", methods=["POST"])
def fyers_disconnect():
    fyers_state["connected"]    = False
    fyers_state["access_token"] = None
    fyers_state["profile"]      = None
    fyers_state["funds"]        = None
    fyers_state["live_prices"]  = {}
    try:
        if os.path.exists(FYERS_TOKEN_FILE):
            os.remove(FYERS_TOKEN_FILE)
    except:
        pass
    return jsonify({"success": True})

# ── Live quotes ──
@app.route("/api/fyers/quotes")
def fyers_quotes():
    symbols = request.args.get("symbols", "NSE:TATASTEEL-EQ,NSE:ONGC-EQ,NSE:SBIN-EQ")
    fy = get_fyers_client()
    if not fy:
        return jsonify({"error": "Not connected"}), 401
    try:
        resp = fy.quotes({"symbols": symbols})
        return jsonify(resp)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Place order ──
@app.route("/api/fyers/order", methods=["POST"])
def fyers_place_order():
    fy = get_fyers_client()
    if not fy:
        return jsonify({"error": "Not connected to Fyers"}), 401
    order = request.json
    try:
        resp = fy.place_order(order)
        return jsonify(resp)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Positions ──
@app.route("/api/fyers/positions")
def fyers_positions():
    fy = get_fyers_client()
    if not fy:
        return jsonify({"error": "Not connected"}), 401
    try:
        return jsonify(fy.positions())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── Orders ──
@app.route("/api/fyers/orders")
def fyers_orders():
    fy = get_fyers_client()
    if not fy:
        return jsonify({"error": "Not connected"}), 401
    try:
        return jsonify(fy.orderbook())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

