import os
import json
import logging
from datetime import datetime, time, timezone
from typing import Optional

import yfinance as yf
import pandas as pd
import numpy as np
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    CallbackQueryHandler,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler

# ====================== CONFIG ======================
TELEGRAM_TOKEN = "YOUR_BOT_TOKEN_HERE"          # Replace with your token from BotFather
ADMIN_ID = 123456789                            # Replace with your Telegram user ID (optional)

DATA_FILE = "paper_trading.json"
CHECK_INTERVAL_MINUTES = 2                      # How often the bot checks for new signals

DEFAULT_BALANCE = 5000.0
DEFAULT_RISK_PERCENT = 1.0                      # 1% risk per trade
MAX_OPEN_TRADES = 1

# Session times (UTC)
LONDON_START = time(7, 0)
LONDON_END = time(16, 0)
NY_START = time(12, 0)
NY_END = time(21, 0)

# ====================================================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# -------------------- Data & Strategy --------------------

def get_gold_data(interval: str = "5m", period: str = "5d") -> Optional[pd.DataFrame]:
    try:
        df = yf.download("GC=F", interval=interval, period=period, progress=False)
        if df.empty:
            return None
        df = df.dropna()
        df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
        return df
    except Exception as e:
        logger.error(f"Error fetching data: {e}")
        return None


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema50"] = EMAIndicator(close=df["close"], window=50).ema_indicator()
    df["rsi"] = RSIIndicator(close=df["close"], window=14).rsi()
    df["atr"] = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14).average_true_range()
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    return df


def is_in_trading_session() -> bool:
    now = datetime.now(timezone.utc).time()
    in_london = LONDON_START <= now <= LONDON_END
    in_ny = NY_START <= now <= NY_END
    return in_london or in_ny


def generate_signal() -> Optional[dict]:
    if not is_in_trading_session():
        return None

    # Higher timeframe bias (15m)
    df_15 = get_gold_data(interval="15m", period="10d")
    if df_15 is None or len(df_15) < 60:
        return None
    df_15 = calculate_indicators(df_15)
    last_15 = df_15.iloc[-1]
    bias = "long" if last_15["close"] > last_15["ema50"] else "short"

    # Entry timeframe (5m)
    df = get_gold_data(interval="5m", period="5d")
    if df is None or len(df) < 50:
        return None
    df = calculate_indicators(df)
    last = df.iloc[-1]
    prev = df.iloc[-2]

    atr = last["atr"]
    if pd.isna(atr) or atr == 0:
        return None

    signal = None

    # Long condition
    if bias == "long":
        breakout = last["close"] > prev["high_20"] and last["volume"] > 1.5 * last["vol_ma"]
        rsi_ok = 40 <= last["rsi"] <= 70
        if breakout and rsi_ok:
            entry = float(last["close"])
            sl = entry - 1.5 * atr
            tp = entry + 2.5 * atr
            signal = {
                "side": "LONG",
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2),
                "atr": round(atr, 2),
                "rsi": round(last["rsi"], 1),
                "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            }

    # Short condition
    elif bias == "short":
        breakout = last["close"] < prev["low_20"] and last["volume"] > 1.5 * last["vol_ma"]
        rsi_ok = 30 <= last["rsi"] <= 60
        if breakout and rsi_ok:
            entry = float(last["close"])
            sl = entry + 1.5 * atr
            tp = entry - 2.5 * atr
            signal = {
                "side": "SHORT",
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2),
                "atr": round(atr, 2),
                "rsi": round(last["rsi"], 1),
                "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            }

    return signal


# -------------------- Paper Trading Engine --------------------

def load_data() -> dict:
    if not os.path.exists(DATA_FILE):
        data = {
            "balance": DEFAULT_BALANCE,
            "risk_percent": DEFAULT_RISK_PERCENT,
            "open_trade": None,
            "closed_trades": [],
            "last_signal_time": None
        }
        save_data(data)
        return data
    with open(DATA_FILE, "r") as f:
        return json.load(f)


def save_data(data: dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)


def open_paper_trade(signal: dict, data: dict) -> dict:
    if data["open_trade"] is not None:
        return data  # already in a trade

    risk_amount = data["balance"] * (data["risk_percent"] / 100)
    entry = signal["entry"]
    sl = signal["sl"]
    risk_per_unit = abs(entry - sl)
    if risk_per_unit == 0:
        return data

    size = risk_amount / risk_per_unit   # in ounces (approximate)

    data["open_trade"] = {
        "side": signal["side"],
        "entry": entry,
        "sl": sl,
        "tp": signal["tp"],
        "size": round(size, 4),
        "risk_amount": round(risk_amount, 2),
        "open_time": signal["time"]
    }
    save_data(data)
    return data


def check_and_close_trade(data: dict) -> tuple[dict, Optional[str]]:
    if data["open_trade"] is None:
        return data, None

    df = get_gold_data(interval="5m", period="1d")
    if df is None or df.empty:
        return data, None

    current_price = float(df["close"].iloc[-1])
    trade = data["open_trade"]
    side = trade["side"]
    entry = trade["entry"]
    sl = trade["sl"]
    tp = trade["tp"]
    size = trade["size"]

    closed = False
    result = None
    pnl = 0.0

    if side == "LONG":
        if current_price <= sl:
            pnl = (sl - entry) * size
            result = "SL HIT"
            closed = True
        elif current_price >= tp:
            pnl = (tp - entry) * size
            result = "TP HIT"
            closed = True
    else:  # SHORT
        if current_price >= sl:
            pnl = (entry - sl) * size
            result = "SL HIT"
            closed = True
        elif current_price <= tp:
            pnl = (entry - tp) * size
            result = "TP HIT"
            closed = True

    if closed:
        data["balance"] = round(data["balance"] + pnl, 2)
        closed_trade = {
            **trade,
            "close_price": round(current_price, 2),
            "pnl": round(pnl, 2),
            "result": result,
            "close_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        }
        data["closed_trades"].append(closed_trade)
        data["open_trade"] = None
        save_data(data)
        return data, f"{result} | PnL: ${pnl:+.2f} | New Balance: ${data['balance']:.2f}"

    return data, None


# -------------------- Telegram Handlers --------------------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "🥇 *Gold Trading Bot* (Paper Trading)\n\n"
        "Strategy: Multi-timeframe Breakout + Volume\n"
        "Timeframe: 5-minute\n"
        "Sessions: London + New York\n\n"
        "Commands:\n"
        "/price – Current gold price\n"
        "/signal – Force check for signal\n"
        "/status – Open trade & balance\n"
        "/performance – Win rate & stats\n"
        "/setrisk <number> – Change risk % (e.g. /setrisk 1.5)\n"
        "/history – Last 5 closed trades\n"
        "/help – Show this message"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def price(update: Update, context: ContextTypes.DEFAULT_TYPE):
    df = get_gold_data(interval="5m", period="1d")
    if df is None:
        await update.message.reply_text("Could not fetch gold price right now.")
        return
    last = df.iloc[-1]
    text = (
        f"🥇 *Gold (GC=F)*\n"
        f"Price: `${last['close']:.2f}`\n"
        f"Time: {last.name.strftime('%Y-%m-%d %H:%M')} UTC"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    data = load_data()
    text = f"💰 *Balance:* `${data['balance']:.2f}`\n"
    text += f"Risk per trade: `{data['risk_percent']}%`\n\n"

    if data["open_trade"]:
        t = data["open_trade"]
        text += (
            f"📈 *Open Trade*\n"
            f"Side: `{t['side']}`\n"
            f"Entry: `${t['entry']}`\n"
            f"SL: `\( {t['sl']}` | TP: ` \){t['tp']}`\n"
            f"Size: `{t['size']}` oz\n"
            f"Opened: {t['open_time']}"
        )
    else:
        text += "No open trade."

    await update.message.reply_text(text, parse_mode="Markdown")


async def performance(update: Update, context: ContextTypes.DEFAULT_TYPE):
    data = load_data()
    trades = data["closed_trades"]
    if not trades:
        await update.message.reply_text("No closed trades yet.")
        return

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    total_pnl = sum(t["pnl"] for t in trades)
    win_rate = len(wins) / len(trades) * 100 if trades else 0

    avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
    avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0
    profit_factor = abs(sum(t["pnl"] for t in wins) / sum(t["pnl"] for t in losses)) if losses and sum(t["pnl"] for t in losses) != 0 else 0

    text = (
        f"📊 *Performance*\n\n"
        f"Total trades: `{len(trades)}`\n"
        f"Wins: `{len(wins)}` | Losses: `{len(losses)}`\n"
        f"Win rate: `{win_rate:.1f}%`\n"
        f"Total PnL: `${total_pnl:+.2f}`\n"
        f"Avg Win: `${avg_win:+.2f}`\n"
        f"Avg Loss: `${avg_loss:+.2f}`\n"
        f"Profit Factor: `{profit_factor:.2f}`\n"
        f"Current Balance: `${data['balance']:.2f}`"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    data = load_data()
    trades = data["closed_trades"][-5:]
    if not trades:
        await update.message.reply_text("No closed trades yet.")
        return

    text = "📜 *Last 5 Closed Trades*\n\n"
    for t in reversed(trades):
        text += (
            f"`{t['side']}` | Entry `\( {t['entry']}` → ` \){t['close_price']}`\n"
            f"PnL: `${t['pnl']:+.2f}` | {t['result']}\n"
            f"{t['close_time']}\n\n"
        )
    await update.message.reply_text(text, parse_mode="Markdown")


async def setrisk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /setrisk 1.5")
        return
    try:
        new_risk = float(context.args[0])
        if not 0.1 <= new_risk <= 5:
            await update.message.reply_text("Risk must be between 0.1% and 5%.")
            return
        data = load_data()
        data["risk_percent"] = new_risk
        save_data(data)
        await update.message.reply_text(f"Risk updated to `{new_risk}%`", parse_mode="Markdown")
    except ValueError:
        await update.message.reply_text("Please enter a valid number.")


async def force_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Checking for signal...")
    signal = generate_signal()
    data = load_data()

    if signal is None:
        await update.message.reply_text("No valid signal right now (or outside session).")
        return

    # Prevent duplicate signals
    if data.get("last_signal_time") == signal["time"]:
        await update.message.reply_text("Signal already processed.")
        return

    data = open_paper_trade(signal, data)
    data["last_signal_time"] = signal["time"]
    save_data(data)

    text = (
        f"🚨 *NEW SIGNAL*\n\n"
        f"Side: `{signal['side']}`\n"
        f"Entry: `${signal['entry']}`\n"
        f"Stop Loss: `${signal['sl']}`\n"
        f"Take Profit: `${signal['tp']}`\n"
        f"RSI: `{signal['rsi']}` | ATR: `{signal['atr']}`\n"
        f"Time: {signal['time']}"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await start(update, context)


# -------------------- Background Job --------------------

async def check_signals(context: ContextTypes.DEFAULT_TYPE):
    data = load_data()

    # First check if open trade should be closed
    data, close_msg = check_and_close_trade(data)
    if close_msg:
        await context.bot.send_message(
            chat_id=context.job.chat_id,
            text=f"✅ Trade Closed\n{close_msg}",
            parse_mode="Markdown"
        )

    # Then look for new signal
    if data["open_trade"] is not None:
        return

    signal = generate_signal()
    if signal is None:
        return

    if data.get("last_signal_time") == signal["time"]:
        return

    data = open_paper_trade(signal, data)
    data["last_signal_time"] = signal["time"]
    save_data(data)

    text = (
        f"🚨 *NEW GOLD SIGNAL*\n\n"
        f"Side: `{signal['side']}`\n"
        f"Entry: `${signal['entry']}`\n"
        f"SL: `\( {signal['sl']}` | TP: ` \){signal['tp']}`\n"
        f"RSI: `{signal['rsi']}`\n"
        f"Time: {signal['time']}"
    )
    await context.bot.send_message(
        chat_id=context.job.chat_id,
        text=text,
        parse_mode="Markdown"
    )


# -------------------- Main --------------------

def main():
    application = Application.builder().token(TELEGRAM_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("price", price))
    application.add_handler(CommandHandler("status", status))
    application.add_handler(CommandHandler("performance", performance))
    application.add_handler(CommandHandler("history", history))
    application.add_handler(CommandHandler("setrisk", setrisk))
    application.add_handler(CommandHandler("signal", force_signal))

    # Schedule automatic checks
    # Note: You must start the job with a chat_id after /start
    async def start_scheduler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        chat_id = update.effective_chat.id
        job_queue = context.job_queue
        # Remove old jobs if any
        current_jobs = job_queue.get_jobs_by_name("signal_checker")
        for job in current_jobs:
            job.schedule_removal()

        job_queue.run_repeating(
            check_signals,
            interval=CHECK_INTERVAL_MINUTES * 60,
            first=10,
            chat_id=chat_id,
            name="signal_checker"
        )
        await update.message.reply_text(
            f"✅ Automatic signal checking started (every {CHECK_INTERVAL_MINUTES} min).\n"
            "Bot is now running in paper trading mode."
        )

    application.add_handler(CommandHandler("start", start_scheduler), group=1)

    print("Bot is starting...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
