import os
import time
from datetime import datetime, timedelta
from io import StringIO

import pandas as pd
import finnhub


class FinnhubRateLimitError(Exception):
    pass


def _client():
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise ValueError("FINNHUB_API_KEY environment variable is not set.")
    return finnhub.Client(api_key=api_key)


def _to_unix(date_str: str) -> int:
    return int(time.mktime(datetime.strptime(date_str, "%Y-%m-%d").timetuple()))


def _format_json(title: str, obj) -> str:
    return f"# {title}\n# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n{obj}"


def get_stock_data(symbol: str, start_date: str, end_date: str) -> str:
    """
    Finnhub replacement for get_stock_data.
    Return OHLCV daily data as CSV-like text, compatible with TradingAgents prompts.
    """
    symbol = symbol.upper()
    client = _client()

    start_ts = _to_unix(start_date)
    end_ts = _to_unix(end_date)

    try:
        res = client.stock_candles(symbol, "D", start_ts, end_ts)
    except Exception as e:
        msg = str(e)
        if "limit" in msg.lower() or "429" in msg:
            raise FinnhubRateLimitError(msg)
        return f"Error retrieving Finnhub stock data for {symbol}: {msg}"

    if not res or res.get("s") != "ok":
        return f"No data found for symbol '{symbol}' between {start_date} and {end_date}. Raw response: {res}"

    df = pd.DataFrame({
        "Date": pd.to_datetime(res["t"], unit="s"),
        "Open": res["o"],
        "High": res["h"],
        "Low": res["l"],
        "Close": res["c"],
        "Volume": res["v"],
    })

    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df = df.round(2)

    header = f"# Stock data for {symbol} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(df)}\n"
    header += f"# Data source: Finnhub\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    return header + df.to_csv(index=False)


def _load_stock_df(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    text = get_stock_data(symbol, start_date, end_date)
    lines = [line for line in text.splitlines() if not line.startswith("#") and line.strip()]
    return pd.read_csv(StringIO("\n".join(lines)))


def get_indicator(symbol: str, indicator: str, curr_date: str, look_back_days: int) -> str:
    """
    Finnhub replacement for get_indicators.
    为了减少 API 依赖，这里用 Finnhub OHLCV 拉原始数据，然后本地计算常用指标。
    """
    indicator = indicator.lower()
    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = curr_dt - timedelta(days=max(look_back_days + 220, 260))
    start_date = start_dt.strftime("%Y-%m-%d")

    df = _load_stock_df(symbol, start_date, curr_date)
    if df.empty:
        return f"No price data available to compute {indicator} for {symbol}"

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["High"] = pd.to_numeric(df["High"], errors="coerce")
    df["Low"] = pd.to_numeric(df["Low"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    close = df["Close"]

    descriptions = {
        "close_50_sma": "50 SMA: medium-term trend indicator.",
        "close_200_sma": "200 SMA: long-term trend benchmark.",
        "close_10_ema": "10 EMA: short-term exponential moving average.",
        "rsi": "RSI: momentum oscillator for overbought/oversold conditions.",
        "macd": "MACD: difference between 12 EMA and 26 EMA.",
        "macds": "MACD Signal: 9 EMA of MACD.",
        "macdh": "MACD Histogram: MACD minus signal.",
        "boll": "Bollinger Middle Band: 20-day SMA.",
        "boll_ub": "Bollinger Upper Band: 20-day SMA + 2 std.",
        "boll_lb": "Bollinger Lower Band: 20-day SMA - 2 std.",
        "atr": "ATR: average true range volatility indicator.",
        "vwma": "VWMA: volume weighted moving average.",
    }

    if indicator == "close_50_sma":
        df[indicator] = close.rolling(50).mean()
    elif indicator == "close_200_sma":
        df[indicator] = close.rolling(200).mean()
    elif indicator == "close_10_ema":
        df[indicator] = close.ewm(span=10, adjust=False).mean()
    elif indicator in ["macd", "macds", "macdh"]:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal
        df["macd"] = macd
        df["macds"] = signal
        df["macdh"] = hist
    elif indicator == "rsi":
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        df[indicator] = 100 - (100 / (1 + rs))
    elif indicator in ["boll", "boll_ub", "boll_lb"]:
        mid = close.rolling(20).mean()
        std = close.rolling(20).std()
        df["boll"] = mid
        df["boll_ub"] = mid + 2 * std
        df["boll_lb"] = mid - 2 * std
    elif indicator == "atr":
        prev_close = close.shift(1)
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        df[indicator] = tr.rolling(14).mean()
    elif indicator == "vwma":
        df[indicator] = (df["Close"] * df["Volume"]).rolling(20).sum() / df["Volume"].rolling(20).sum()
    else:
        raise ValueError(
            f"Indicator {indicator} is not supported. Please choose from: "
            f"{list(descriptions.keys())}"
        )

    out = df[["Date", indicator]].dropna().tail(look_back_days).round(4)

    return (
        f"## {indicator} for {symbol.upper()} from Finnhub OHLCV\n\n"
        f"{descriptions.get(indicator, '')}\n\n"
        f"{out.to_csv(index=False)}"
    )


def get_fundamentals(ticker: str, curr_date: str = None) -> str:
    """
    Finnhub replacement for get_fundamentals.
    Combines company profile and basic financial metrics.
    """
    ticker = ticker.upper()
    client = _client()

    try:
        profile = client.company_profile2(symbol=ticker)
        metrics = client.company_basic_financials(ticker, "all")
    except Exception as e:
        return f"Error retrieving Finnhub fundamentals for {ticker}: {str(e)}"

    return _format_json(
        f"Finnhub Fundamentals for {ticker}",
        {
            "profile": profile,
            "basic_financials": metrics,
            "curr_date": curr_date,
        },
    )


def _get_financials_reported(ticker: str, freq: str = "quarterly", curr_date: str = None) -> dict:
    client = _client()
    ticker = ticker.upper()

    freq_map = {
        "quarterly": "quarterly",
        "annual": "annual",
    }
    finnhub_freq = freq_map.get(freq.lower(), "quarterly")

    data = client.financials_reported(symbol=ticker, freq=finnhub_freq)

    if curr_date and isinstance(data, dict) and "data" in data:
        data["data"] = [
            item for item in data["data"]
            if item.get("endDate", "") <= curr_date
        ]

    return data


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    data = _get_financials_reported(ticker, freq, curr_date)
    return _format_json(f"Finnhub reported financials / balance sheet source for {ticker.upper()} ({freq})", data)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    data = _get_financials_reported(ticker, freq, curr_date)
    return _format_json(f"Finnhub reported financials / cash flow source for {ticker.upper()} ({freq})", data)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    data = _get_financials_reported(ticker, freq, curr_date)
    return _format_json(f"Finnhub reported financials / income statement source for {ticker.upper()} ({freq})", data)


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    """
    Finnhub replacement for company-specific news.
    """
    ticker = ticker.upper()
    client = _client()

    try:
        news = client.company_news(ticker, _from=start_date, to=end_date)
    except Exception as e:
        return f"Error fetching Finnhub news for {ticker}: {str(e)}"

    if not news:
        return f"No news found for {ticker} between {start_date} and {end_date}"

    lines = [f"## {ticker} News, from {start_date} to {end_date}:\n"]
    for article in news[:20]:
        dt = article.get("datetime")
        date_text = datetime.fromtimestamp(dt).strftime("%Y-%m-%d %H:%M:%S") if dt else "Unknown time"
        lines.append(f"### {article.get('headline', 'No title')} (source: {article.get('source', 'Unknown')}, {date_text})")
        if article.get("summary"):
            lines.append(article["summary"])
        if article.get("url"):
            lines.append(f"Link: {article['url']}")
        lines.append("")

    return "\n".join(lines)


def get_global_news(curr_date: str, look_back_days: int = 7, limit: int = 10) -> str:
    """
    Finnhub replacement for global/macro news.
    """
    client = _client()

    try:
        news = client.general_news("general", min_id=0)
    except Exception as e:
        return f"Error fetching Finnhub global news: {str(e)}"

    if not news:
        return f"No global news found for {curr_date}"

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = curr_dt - timedelta(days=look_back_days)

    lines = [f"## Global Market News, from {start_dt.strftime('%Y-%m-%d')} to {curr_date}:\n"]
    count = 0

    for article in news:
        dt = article.get("datetime")
        if dt:
            pub_dt = datetime.fromtimestamp(dt)
            if pub_dt < start_dt or pub_dt > curr_dt + timedelta(days=1):
                continue
            date_text = pub_dt.strftime("%Y-%m-%d %H:%M:%S")
        else:
            date_text = "Unknown time"

        lines.append(f"### {article.get('headline', 'No title')} (source: {article.get('source', 'Unknown')}, {date_text})")
        if article.get("summary"):
            lines.append(article["summary"])
        if article.get("url"):
            lines.append(f"Link: {article['url']}")
        lines.append("")

        count += 1
        if count >= limit:
            break

    if count == 0:
        return f"No global news found for {curr_date} within lookback window"

    return "\n".join(lines)


def get_insider_transactions(ticker: str) -> str:
    """
    Finnhub replacement for insider transactions.
    """
    ticker = ticker.upper()
    client = _client()

    try:
        data = client.stock_insider_transactions(ticker)
    except Exception as e:
        return f"Error retrieving Finnhub insider transactions for {ticker}: {str(e)}"

    return _format_json(f"Finnhub Insider Transactions for {ticker}", data)