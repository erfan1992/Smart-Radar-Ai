import os, json, sqlite3, logging, math, io
from pathlib import Path
from datetime import datetime, timezone, timedelta

import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "radar_ai.sqlite"
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("SmartRadarAI")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TIMEFRAMES = {"5m": ("5m", "60d"), "15m": ("15m", "60d"), "1h": ("1h", "730d")}
PIVOT_LEFT = 2
PIVOT_RIGHT = 2
ATR_PERIOD = 14
MIN_BARS = 100
MIN_MODEL_SAMPLES = 100
MODEL_MIN_CLASS_SAMPLES = 10

def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL, timeframe TEXT NOT NULL, side TEXT NOT NULL,
            signal_time TEXT NOT NULL, entry REAL NOT NULL, stop REAL NOT NULL,
            tp1 REAL NOT NULL, tp2 REAL NOT NULL, tp3 REAL NOT NULL,
            atr REAL NOT NULL, score REAL NOT NULL, pattern TEXT NOT NULL,
            features TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'OPEN',
            outcome TEXT, exit_time TEXT, exit_price REAL,
            UNIQUE(symbol, timeframe, side, signal_time)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS scan_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_time TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
            status TEXT NOT NULL, detail TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            report_date TEXT PRIMARY KEY
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trained_at TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            train_count INTEGER NOT NULL,
            validation_count INTEGER NOT NULL,
            balanced_accuracy REAL,
            status TEXT NOT NULL,
            details TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_artifacts (
            model_name TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            balanced_accuracy REAL NOT NULL,
            model_blob BLOB NOT NULL
        )
    """)
    con.commit()
    return con

def log_scan(con, symbol, tf, status, detail=""):
    con.execute("INSERT INTO scan_log(scan_time,symbol,timeframe,status,detail) VALUES(?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), symbol, tf, status, str(detail)[:500]))
    con.commit()

def download_market_data(symbols, interval, period):
    try:
        raw = yf.download(
            tickers=symbols, period=period, interval=interval,
            group_by="ticker", auto_adjust=False, progress=False,
            threads=True, prepost=False
        )
        if raw is None or raw.empty:
            return {}
        out = {}
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = set(raw.columns.get_level_values(0))
            for symbol in symbols:
                if symbol in level0:
                    frame = raw[symbol].copy()
                else:
                    # yfinance column order can vary between versions
                    try:
                        frame = raw.xs(symbol, axis=1, level=1).copy()
                    except Exception:
                        continue
                out[symbol] = clean_frame(frame, interval)
        else:
            if len(symbols) == 1:
                out[symbols[0]] = clean_frame(raw, interval)
        return {k:v for k,v in out.items() if v is not None and not v.empty}
    except Exception as exc:
        log.warning("Download failed (%s): %s", interval, exc)
        return {}

def clean_frame(df, interval):
    if df is None or df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return None
    df = df[needed].dropna(subset=["Open","High","Low","Close"])
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    minutes = {"5m":5, "15m":15, "1h":60}[interval]
    # Yahoo timestamps represent candle opens; retain only fully closed candles.
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=minutes)
    df = df[df.index + pd.Timedelta(minutes=minutes) <= cutoff]
    return df[~df.index.duplicated(keep="last")].sort_index()

def add_indicators(df):
    x = df.copy()
    prev = x["Close"].shift(1)
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev).abs(),
        (x["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    x["ATR"] = tr.rolling(ATR_PERIOD).mean()
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = 100 - (100 / (1 + rs))
    x["RET1"] = x["Close"].pct_change()
    x["VOLATILITY"] = x["RET1"].rolling(20).std()
    return x.dropna()

def confirmed_pivots(df):
    highs, lows = [], []
    h = df["High"].to_numpy()
    l = df["Low"].to_numpy()
    for i in range(PIVOT_LEFT, len(df)-PIVOT_RIGHT):
        if h[i] == np.max(h[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]):
            highs.append((i, float(h[i])))
        if l[i] == np.min(l[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]):
            lows.append((i, float(l[i])))
    return highs, lows

def make_features(df):
    row = df.iloc[-1]
    close = float(row.Close)
    atr = float(row.ATR)
    if not np.isfinite(atr) or atr <= 0:
        return None
    return {
        "ema_gap_atr": float((row.EMA20-row.EMA50)/atr),
        "price_ema20_atr": float((close-row.EMA20)/atr),
        "rsi": float(row.RSI),
        "atr_pct": float(atr/close*100),
        "return_1": float(row.RET1),
        "volatility": float(row.VOLATILITY),
        "range_atr": float((row.High-row.Low)/atr),
    }

def detect_setup(df):
    if len(df) < MIN_BARS:
        return None
    highs, lows = confirmed_pivots(df)
    row = df.iloc[-1]
    close, atr = float(row.Close), float(row.ATR)
    if not np.isfinite(atr) or atr <= 0 or len(highs) < 2 or len(lows) < 2:
        return None

    # Reconstructed version of the first bot's confirmed structure logic:
    # breakout -> continuation structure -> confirmed pullback pivot.
    last_high = highs[-1][1]
    prev_high = highs[-2][1]
    last_low = lows[-1][1]
    prev_low = lows[-2][1]
    prior = df.iloc[-2]
    buffer = 0.15 * atr

    side = None
    pattern = None
    score = 5.0

    bullish_structure = last_high > prev_high and last_low > prev_low
    bearish_structure = last_high < prev_high and last_low < prev_low

    # Confirmed breakout/retest candidate: close reclaims the prior swing level
    # after a pullback, while EMA alignment and RSI provide lightweight filters.
    if bullish_structure and close > last_high + buffer and close > row.EMA20 > row.EMA50 and 50 <= row.RSI <= 78:
        side, pattern, score = "BUY", "STRUCTURE_BREAKOUT", 7.0
    elif bearish_structure and close < last_low - buffer and close < row.EMA20 < row.EMA50 and 22 <= row.RSI <= 50:
        side, pattern, score = "SELL", "STRUCTURE_BREAKDOWN", 7.0
    else:
        # Additional independent pattern family: volatility compression followed by range expansion.
        recent = df.iloc[-21:-1]
        old_range = float((recent.High.max()-recent.Low.min()))
        current_range = float(row.High-row.Low)
        if old_range > 0 and current_range > 1.6 * float((recent.High-recent.Low).median()):
            if close > float(recent.High.max()) and close > row.EMA20 and row.RSI < 80:
                side, pattern, score = "BUY", "RANGE_EXPANSION", 6.5
            elif close < float(recent.Low.min()) and close < row.EMA20 and row.RSI > 20:
                side, pattern, score = "SELL", "RANGE_EXPANSION", 6.5

    if not side:
        return None

    # A score is a rule score, not a probability or claimed win rate.
    if abs(float(row.EMA20-row.EMA50))/atr > 0.25:
        score += 0.5
    if side == "BUY":
        stop = min(float(row.Low), close - 1.2*atr)
        risk = close-stop
        if risk <= 0: return None
        tps = [close+risk, close+2*risk, close+3*risk]
    else:
        stop = max(float(row.High), close + 1.2*atr)
        risk = stop-close
        if risk <= 0: return None
        tps = [close-risk, close-2*risk, close-3*risk]

    features = make_features(df)
    if not features:
        return None
    return {
        "side":side, "pattern":pattern, "score":min(score,10),
        "entry":close, "stop":stop, "tp1":tps[0], "tp2":tps[1], "tp3":tps[2],
        "atr":atr, "features":features, "signal_time":df.index[-1].isoformat()
    }

def already_exists(con, symbol, tf, signal):
    cur = con.execute("SELECT 1 FROM signals WHERE symbol=? AND timeframe=? AND side=? AND signal_time=?",
                      (symbol, tf, signal["side"], signal["signal_time"]))
    return cur.fetchone() is not None

def save_signal(con, symbol, tf, s):
    con.execute("""INSERT OR IGNORE INTO signals
        (symbol,timeframe,side,signal_time,entry,stop,tp1,tp2,tp3,atr,score,pattern,features)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (symbol,tf,s["side"],s["signal_time"],s["entry"],s["stop"],s["tp1"],s["tp2"],s["tp3"],
         s["atr"],s["score"],s["pattern"],json.dumps(s["features"])))
    con.commit()

def update_outcomes(con, symbol, tf, df):
    rows = con.execute("""SELECT id,side,signal_time,stop,tp2 FROM signals
                          WHERE symbol=? AND timeframe=? AND status='OPEN'""",(symbol,tf)).fetchall()
    for sid, side, signal_time, stop, tp2 in rows:
        try:
            start = pd.Timestamp(signal_time)
            future = df[df.index > start]
            if future.empty:
                continue
            outcome, exit_time, exit_price = None, None, None
            for ts, candle in future.iterrows():
                hit_stop = float(candle.Low) <= stop if side=="BUY" else float(candle.High) >= stop
                hit_target = float(candle.High) >= tp2 if side=="BUY" else float(candle.Low) <= tp2
                # Conservative same-candle rule: stop wins if both levels touched.
                if hit_stop:
                    outcome, exit_time, exit_price = "LOSS", ts.isoformat(), float(stop)
                    break
                if hit_target:
                    outcome, exit_time, exit_price = "WIN_2R", ts.isoformat(), float(tp2)
                    break
            if outcome is None and len(future) >= 72:
                last = future.iloc[71]
                outcome, exit_time, exit_price = "TIMEOUT", future.index[71].isoformat(), float(last.Close)
            if outcome:
                con.execute("UPDATE signals SET status='CLOSED',outcome=?,exit_time=?,exit_price=? WHERE id=?",
                            (outcome,exit_time,exit_price,sid))
        except Exception as exc:
            log.warning("Outcome update failed for signal %s: %s", sid, exc)
    con.commit()

def create_chart(df, symbol, tf, s):
    fig, ax = plt.subplots(figsize=(12,6), facecolor="#101722")
    ax.set_facecolor("#101722")
    view = df.tail(70)
    x = np.arange(len(view))
    for i, (_, r) in enumerate(view.iterrows()):
        color = "#19c37d" if r.Close >= r.Open else "#ef5350"
        ax.vlines(i, r.Low, r.High, color=color, linewidth=1)
        body_low = min(r.Open,r.Close)
        body_h = max(abs(r.Close-r.Open), s["atr"]*0.015)
        ax.add_patch(Rectangle((i-0.28,body_low),0.56,body_h,color=color,alpha=.9))
    ax.plot(x,view.EMA20,color="#f5c542",linewidth=1.2,label="EMA20")
    ax.plot(x,view.EMA50,color="#42a5f5",linewidth=1.2,label="EMA50")
    for level,label,color in [(s["entry"],"ENTRY","#ffffff"),(s["stop"],"SL","#ef5350"),
                              (s["tp1"],"TP1","#19c37d"),(s["tp2"],"TP2","#19c37d"),(s["tp3"],"TP3","#19c37d")]:
        ax.axhline(level,color=color,linestyle="--",linewidth=.9,alpha=.8)
        ax.text(len(view)-1,level,f" {label}",color=color,fontsize=8,va="center")
    ax.set_title(f"{symbol} | {tf} | {s['side']} | {s['pattern']} | score {s['score']:.1f}/10",
                 color="white",fontsize=12)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(alpha=.12,color="white")
    for spine in ax.spines.values(): spine.set_color("#344054")
    ax.legend(facecolor="#101722",labelcolor="white",loc="upper left")
    fig.tight_layout()
    path=CHART_DIR/f"{symbol.replace('=','_').replace('/','_')}_{tf}_{s['signal_time'][:10]}.png"
    fig.savefig(path,dpi=130,facecolor=fig.get_facecolor())
    plt.close(fig)
    return path

def telegram_send(text, photo=None):
    if not TOKEN or not CHAT_ID:
        log.info("Telegram secrets missing; signal retained locally.")
        return False
    try:
        if photo and Path(photo).exists():
            with open(photo,"rb") as f:
                r=requests.post(f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                                data={"chat_id":CHAT_ID,"caption":text,"parse_mode":"HTML"},
                                files={"photo":f},timeout=30)
        else:
            r=requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                            data={"chat_id":CHAT_ID,"text":text,"parse_mode":"HTML"},timeout=20)
        r.raise_for_status()
        return True
    except Exception as exc:
        log.error("Telegram send failed: %s",exc)
        return False

def fmt_price(x):
    return f"{x:.8g}"

def signal_message(symbol, tf, s):
    return (
        f"🧠 <b>SMART RADAR AI | {symbol}</b>\n"
        f"جهت: <b>{s['side']}</b> | تایم‌فریم: <b>{tf}</b>\n"
        f"الگو: <b>{s['pattern']}</b>\n"
        f"ورود مرجع: <code>{fmt_price(s['entry'])}</code>\n"
        f"حد ضرر: <code>{fmt_price(s['stop'])}</code>\n"
        f"TP1: <code>{fmt_price(s['tp1'])}</code>\n"
        f"TP2: <code>{fmt_price(s['tp2'])}</code>\n"
        f"TP3: <code>{fmt_price(s['tp3'])}</code>\n"
        f"امتیاز قوانین: <b>{s['score']:.1f}/10</b>\n"
        f"زمان کندل بسته‌شده: {s['signal_time']}\n"
        f"⚠️ این خروجی تحلیل آزمایشی است، نه احتمال سود و نه توصیه مالی."
    )

def lightweight_learning_report(con):
    rows=con.execute("SELECT outcome,COUNT(*) FROM signals WHERE status='CLOSED' GROUP BY outcome").fetchall()
    total=sum(n for _,n in rows)
    wins=sum(n for o,n in rows if o=="WIN_2R")
    losses=sum(n for o,n in rows if o=="LOSS")
    return total,wins,losses,rows

def send_daily_report_if_due(con, model_status="مدل هنوز ارزیابی نشده است."):
    today = datetime.now(timezone.utc).date().isoformat()
    sent = con.execute("SELECT 1 FROM reports WHERE report_date=?", (today,)).fetchone()
    if sent:
        return
    total, wins, losses, groups = lightweight_learning_report(con)
    rate = (wins / (wins + losses) * 100) if (wins + losses) else 0
    by_pattern = con.execute("""
        SELECT pattern, outcome, COUNT(*) FROM signals
        WHERE status='CLOSED' GROUP BY pattern, outcome ORDER BY pattern
    """).fetchall()
    latest = con.execute("""
        SELECT trained_at, sample_count, balanced_accuracy, status
        FROM model_runs ORDER BY id DESC LIMIT 1
    """).fetchone()
    lines = [
        "📊 <b>گزارش روزانه Smart Radar AI</b>",
        f"نتایج بسته‌شده: <b>{total}</b>",
        f"بردهای رسیدن به 2R: <b>{wins}</b>",
        f"ضررهای حدضرر: <b>{losses}</b>",
        f"نرخ برد بین برد/باخت‌های قطعی: <b>{rate:.1f}%</b>",
        "",
        "🧠 <b>وضعیت شبکه عصبی آزمایشی</b>",
        html_escape(model_status),
    ]
    if latest:
        trained_at, sample_count, accuracy, status = latest
        acc_text = f"{accuracy:.3f}" if accuracy is not None else "ثبت نشده"
        lines.append(f"آخرین آموزش: {trained_at} | نمونه: {sample_count} | Balanced accuracy: {acc_text} | وضعیت: {html_escape(status)}")
    lines.extend(["", "<b>عملکرد الگوها:</b>"])
    if by_pattern:
        for pattern, outcome, count in by_pattern:
            lines.append(f"• {pattern} | {outcome}: {count}")
    else:
        lines.append("هنوز نتیجه بسته‌شده‌ای برای گزارش وجود ندارد.")
    lines.extend(["", "این آمار تاریخی است و تضمین عملکرد آینده نیست."])
    # Mark the report as sent only after Telegram confirms success.
    if telegram_send("\n".join(lines)):
        con.execute("INSERT OR IGNORE INTO reports(report_date) VALUES(?)", (today,))
        con.commit()

def html_escape(value):
    import html
    return html.escape(str(value))

def maybe_train_light_model(con):
    """Train a tiny MLP on confirmed outcomes; save it in SQLite, never use it for signals."""
    rows = con.execute("""
        SELECT features, outcome, signal_time FROM signals
        WHERE status='CLOSED' AND outcome IN ('WIN_2R','LOSS')
        ORDER BY signal_time, id
    """).fetchall()
    sample_count = len(rows)
    if sample_count < MIN_MODEL_SAMPLES:
        return f"در انتظار داده واقعی: {sample_count}/{MIN_MODEL_SAMPLES} نتیجه قطعی؛ مدل هنوز آموزش ندیده است."

    today = datetime.now(timezone.utc).date().isoformat()
    previous = con.execute("""
        SELECT trained_at, sample_count, balanced_accuracy, status
        FROM model_runs ORDER BY id DESC LIMIT 1
    """).fetchone()
    if previous and str(previous[0])[:10] == today:
        score_text = f"{previous[2]:.3f}" if previous[2] is not None else "ناموجود"
        return f"امروز قبلاً آموزش/ارزیابی شده؛ نمونه‌ها: {previous[1]}، balanced accuracy: {score_text}، وضعیت: {previous[3]}"

    try:
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.neural_network import MLPClassifier
        from sklearn.metrics import balanced_accuracy_score

        feature_names = sorted(json.loads(rows[0][0]).keys())
        X, y = [], []
        for feat, label, _ in rows:
            values = json.loads(feat)
            if any(k not in values or not np.isfinite(float(values[k])) for k in feature_names):
                continue
            X.append([float(values[k]) for k in feature_names])
            y.append(1 if label == "WIN_2R" else 0)

        if len(X) < MIN_MODEL_SAMPLES:
            raise ValueError(f"فقط {len(X)} ردیف ویژگی معتبر باقی ماند.")

        split = int(len(X) * 0.80)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        if len(X_test) < 20:
            raise ValueError("برای آزمون زمانی مستقل حداقل ۲۰ نمونه لازم است.")
        if len(set(y_train)) < 2 or len(set(y_test)) < 2:
            raise ValueError("هر دو کلاس برد و باخت باید در بخش آموزش و آزمون وجود داشته باشند.")
        if min(y_train.count(0), y_train.count(1)) < MODEL_MIN_CLASS_SAMPLES:
            raise ValueError("تعداد نمونه یکی از کلاس‌ها در بخش آموزش هنوز کافی نیست.")

        model = Pipeline([
            ("scale", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(16, 8), activation="relu", solver="adam",
                alpha=0.001, learning_rate_init=0.001, max_iter=500,
                early_stopping=False, random_state=42, tol=0.0005
            ))
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = float(balanced_accuracy_score(y_test, predictions))
        buffer = io.BytesIO()
        joblib.dump({"pipeline": model, "feature_names": feature_names}, buffer)
        blob = buffer.getvalue()
        trained_at = datetime.now(timezone.utc).isoformat()
        status = "SHADOW_ONLY" if score >= 0.55 else "LOW_VALIDATION_SCORE_SHADOW_ONLY"
        details = (
            f"MLPClassifier آزمایشی؛ آموزش زمانی {len(X_train)} نمونه و آزمون مستقل {len(X_test)} نمونه؛ "
            f"balanced accuracy={score:.3f}. مدل در سیگنال‌دهی استفاده نمی‌شود."
        )
        con.execute("""
            INSERT INTO model_runs(trained_at,sample_count,train_count,validation_count,balanced_accuracy,status,details)
            VALUES(?,?,?,?,?,?,?)
        """, (trained_at, len(X), len(X_train), len(X_test), score, status, details))
        con.execute("""
            INSERT INTO model_artifacts(model_name,created_at,sample_count,balanced_accuracy,model_blob)
            VALUES('shadow_mlp',?,?,?,?)
            ON CONFLICT(model_name) DO UPDATE SET
                created_at=excluded.created_at, sample_count=excluded.sample_count,
                balanced_accuracy=excluded.balanced_accuracy, model_blob=excluded.model_blob
        """, (trained_at, len(X), score, sqlite3.Binary(blob)))
        con.commit()
        log.info("Neural network training saved to SQLite: samples=%s accuracy=%.3f", len(X), score)
        telegram_send(
            "🧠 <b>گزارش آموزش شبکه عصبی Smart Radar</b>\n"
            f"نمونه‌های واقعی: <b>{len(X)}</b>\n"
            f"آموزش: <b>{len(X_train)}</b> | آزمون مستقل: <b>{len(X_test)}</b>\n"
            f"Balanced accuracy: <b>{score:.3f}</b>\n"
            f"وضعیت: <b>{status}</b>\n"
            "مدل فقط در حالت آزمایشی ذخیره شده و هنوز در ساخت یا فیلتر سیگنال‌ها دخالت ندارد."
        )
        return details
    except Exception as exc:
        trained_at = datetime.now(timezone.utc).isoformat()
        detail = f"آموزش شبکه عصبی انجام نشد: {exc}"
        con.execute("""
            INSERT INTO model_runs(trained_at,sample_count,train_count,validation_count,balanced_accuracy,status,details)
            VALUES(?,?,0,0,NULL,'TRAINING_SKIPPED',?)
        """, (trained_at, sample_count, detail))
        con.commit()
        log.warning(detail)
        return detail

def main():
    con=db()
    symbols=CONFIG.get("symbols",{})
    min_score=float(CONFIG.get("min_score",7))
    all_symbols=list(symbols.keys())
    if not all_symbols:
        log.error("No symbols in config.json")
        return

    # Download in batches by timeframe to reduce request count.
    for tf,(interval,period) in TIMEFRAMES.items():
        frames=download_market_data(all_symbols,interval,period)
        for symbol in all_symbols:
            df=frames.get(symbol)
            if df is None or len(df)<MIN_BARS:
                log_scan(con,symbol,tf,"NO_DATA","داده کافی یا قابل‌دسترسی نیست")
                continue
            try:
                df=add_indicators(df)
                update_outcomes(con,symbol,tf,df)
                s=detect_setup(df)
                if not s or s["score"] < min_score:
                    log_scan(con,symbol,tf,"NO_SIGNAL","شرایط تأییدشده وجود نداشت")
                    continue
                if already_exists(con,symbol,tf,s):
                    log_scan(con,symbol,tf,"DUPLICATE","سیگنال قبلاً ثبت شده")
                    continue
                save_signal(con,symbol,tf,s)
                chart=create_chart(df,symbol,tf,s)
                telegram_send(signal_message(symbol,tf,s),chart)
                log_scan(con,symbol,tf,"SIGNAL",s["pattern"])
            except Exception as exc:
                log.exception("Symbol processing error %s %s",symbol,tf)
                log_scan(con,symbol,tf,"ERROR",exc)

    total,wins,losses,groups=lightweight_learning_report(con)
    model_status=maybe_train_light_model(con)
    log.info("Closed outcomes=%s | wins=%s | losses=%s | groups=%s",total,wins,losses,groups)
    log.info("Learning: %s",model_status)
    send_daily_report_if_due(con, model_status)
    con.close()

if __name__=="__main__":
    main()