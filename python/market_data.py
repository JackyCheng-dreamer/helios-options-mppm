"""Public market data & option chain adapters (Python 3.13 stdlib only).

Sources (zero API keys required):
  1. Yahoo Finance public chart API (`v8/finance/chart/{SYM}`) for underlying OHLCV bars & spot.
  2. Nasdaq public option-chain API (`api.nasdaq.com/api/quote/{SYM}/option-chain`) for US OPRA quotes.
  3. Deribit public API (`www.deribit.com/api/v2/public`) for 24/7 crypto option quotes (graceful probe).
  4. Optional caller-supplied overrides: PRICE_FEED_URL, REFERENCE_PRICES, REFERENCE_PRICE.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

try:
    from .pricing import parse_option_symbol
except ImportError:
    from pricing import parse_option_symbol

DEFAULT_DERIBIT_API_URL = "https://www.deribit.com/api/v2/public"
BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

ETF_UNDERLYINGS = frozenset({"SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "GLD", "TLT"})
OCC_SLUG_RE = re.compile(r"/([a-z]{1,6})-+\d{6}[cp]\d{8}$", re.IGNORECASE)
OCC_COMPACT_RE = re.compile(r"([a-z]{1,6})-+(\d{6}[cp]\d{8})$", re.IGNORECASE)


@dataclass(frozen=True)
class BarSeries:
    symbol: str
    spot: float
    timestamps: list[int]
    closes: list[float]
    highs: list[float]
    lows: list[float]
    volumes: list[float]
    bars_per_year: float = 252.0 * 26.0


@dataclass(frozen=True)
class OptionQuote:
    symbol: str
    venue: str  # "ALPACA_OPRA" or "DERIBIT"
    underlying: str
    expiry: date
    option_type: str  # "call" or "put"
    strike: float
    bid: float
    ask: float
    last: float = 0.0
    volume: int = 0
    open_interest: int = 0
    multiplier: float = 100.0
    iv_hint: float | None = None
    source: str = ""

    @property
    def mid(self) -> float:
        if self.bid > 0.0 and self.ask > 0.0:
            return 0.5 * (self.bid + self.ask)
        return max(self.bid, self.ask, self.last)

    @property
    def spread(self) -> float:
        if self.bid > 0.0 and self.ask >= self.bid:
            return self.ask - self.bid
        return 0.0

    @property
    def spread_pct(self) -> float:
        m = self.mid
        return (self.spread / m) if m > 0.0 else 999.0


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 15) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", "User-Agent": BROWSER_UA}
    if headers:
        hdrs.update(headers)
    req = Request(url, method="GET", headers=hdrs)
    try:
        with urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            return doc if isinstance(doc, dict) else {}
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GET {url} HTTP {exc.code}: {body[:200]}") from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"GET {url} failed: {exc}") from exc


def _parse_float(raw: Any) -> float:
    if raw is None:
        return 0.0
    text = str(raw).strip().replace(",", "").replace("$", "")
    if not text or text in ("--", "-", "N/A", "null", "None"):
        return 0.0
    try:
        val = float(text)
        return val if math.isfinite(val) else 0.0
    except ValueError:
        return 0.0


def _parse_int(raw: Any) -> int:
    val = _parse_float(raw)
    return int(round(val)) if val > 0.0 else 0


def parse_reference_prices(raw: str | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    text = (os.environ.get("REFERENCE_PRICES", "") if raw is None else raw).strip()
    if not text:
        return out
    if text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key, val in parsed.items():
                num = float(val)
                if math.isfinite(num) and num > 0.0:
                    out[str(key).strip().upper()] = num
        return out
    for pair in text.split(","):
        if "=" not in pair:
            continue
        sym, val = pair.split("=", 1)
        num = float(val.strip())
        if sym.strip() and math.isfinite(num) and num > 0.0:
            out[sym.strip().upper()] = num
    return out


def fetch_yahoo_bars(
    symbol: str,
    interval: str = "15m",
    range_str: str = "5d",
    bars_per_year: float = 252.0 * 26.0,
) -> BarSeries | None:
    """Fetch intraday OHLCV bars for a US stock/ETF underlying from Yahoo Finance chart API."""
    sym = symbol.strip().upper()
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(sym, safe='')}"
        f"?range={quote(range_str, safe='')}&interval={quote(interval, safe='')}"
    )
    doc = _http_get_json(url, timeout=12)
    results = (doc.get("chart") or {}).get("result") or []
    if not results:
        return None
    res = results[0]
    meta = res.get("meta") or {}
    timestamps_raw = res.get("timestamp") or []
    quote_list = (res.get("indicators") or {}).get("quote") or []
    if not quote_list:
        return None
    q = quote_list[0]
    closes_raw = q.get("close") or []
    highs_raw = q.get("high") or []
    lows_raw = q.get("low") or []
    vols_raw = q.get("volume") or []

    ts_out: list[int] = []
    c_out: list[float] = []
    h_out: list[float] = []
    l_out: list[float] = []
    v_out: list[float] = []
    for i, c in enumerate(closes_raw):
        if c is None:
            continue
        cf = float(c)
        if not (math.isfinite(cf) and cf > 0.0):
            continue
        ts = int(timestamps_raw[i]) if i < len(timestamps_raw) and timestamps_raw[i] is not None else 0
        hf = float(highs_raw[i]) if i < len(highs_raw) and highs_raw[i] is not None else cf
        lf = float(lows_raw[i]) if i < len(lows_raw) and lows_raw[i] is not None else cf
        vf = float(vols_raw[i]) if i < len(vols_raw) and vols_raw[i] is not None else 0.0
        ts_out.append(ts)
        c_out.append(cf)
        h_out.append(hf if math.isfinite(hf) and hf > 0.0 else cf)
        l_out.append(lf if math.isfinite(lf) and lf > 0.0 else cf)
        v_out.append(vf if math.isfinite(vf) and vf >= 0.0 else 0.0)

    if not c_out:
        return None
    spot_meta = _parse_float(meta.get("regularMarketPrice"))
    spot = spot_meta if spot_meta > 0.0 else c_out[-1]
    return BarSeries(
        symbol=sym,
        spot=spot,
        timestamps=ts_out,
        closes=c_out,
        highs=h_out,
        lows=l_out,
        volumes=v_out,
        bars_per_year=bars_per_year,
    )


def _occ_from_nasdaq_drilldown(drilldown: str) -> str | None:
    if not drilldown:
        return None
    m = OCC_COMPACT_RE.search(drilldown.strip())
    if not m:
        return None
    root, tail = m.groups()
    return f"{root.upper()}{tail.upper()}"


def fetch_nasdaq_option_chain(
    underlying: str,
    today: date | None = None,
    min_dte: int = 3,
    max_dte: int = 21,
    limit: int = 120,
) -> list[OptionQuote]:
    """Fetch near-ATM US listed option chain quotes from Nasdaq public endpoint."""
    sym = underlying.strip().upper()
    asset_class = "etf" if sym in ETF_UNDERLYINGS else "stocks"
    ref_day = today or datetime.now(timezone.utc).date()
    from_date = (ref_day + timedelta(days=max(1, min_dte))).isoformat()
    to_date = (ref_day + timedelta(days=max(min_dte + 1, max_dte))).isoformat()
    url = (
        f"https://api.nasdaq.com/api/quote/{quote(sym, safe='')}/option-chain"
        f"?assetclass={asset_class}&limit={limit}&fromdate={from_date}&todate={to_date}"
        f"&money=at&type=all"
    )
    doc = _http_get_json(url, timeout=15)
    rows = ((doc.get("data") or {}).get("table") or {}).get("rows") or []
    quotes: list[OptionQuote] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("strike"):
            continue
        strike = _parse_float(row.get("strike"))
        if strike <= 0.0:
            continue
        drill = str(row.get("drillDownURL") or "")
        occ_call = _occ_from_nasdaq_drilldown(drill)
        if not occ_call:
            continue
        parsed_c = parse_option_symbol(occ_call)
        if parsed_c is None:
            continue
        # Derive matching put symbol from parsed call components (drillDownURL always uses 'c' or 'p').
        occ_put = occ_call[:-9] + "P" + occ_call[-8:]
        occ_call_norm = occ_call[:-9] + "C" + occ_call[-8:]

        c_bid = _parse_float(row.get("c_Bid"))
        c_ask = _parse_float(row.get("c_Ask"))
        if c_bid > 0.0 and c_ask >= c_bid:
            quotes.append(
                OptionQuote(
                    symbol=occ_call_norm,
                    venue="ALPACA_OPRA",
                    underlying=sym,
                    expiry=parsed_c.expiry,
                    option_type="call",
                    strike=strike,
                    bid=c_bid,
                    ask=c_ask,
                    last=_parse_float(row.get("c_Last")),
                    volume=_parse_int(row.get("c_Volume")),
                    open_interest=_parse_int(row.get("c_Openinterest")),
                    multiplier=100.0,
                    source="nasdaq",
                )
            )

        p_bid = _parse_float(row.get("p_Bid"))
        p_ask = _parse_float(row.get("p_Ask"))
        if p_bid > 0.0 and p_ask >= p_bid:
            quotes.append(
                OptionQuote(
                    symbol=occ_put,
                    venue="ALPACA_OPRA",
                    underlying=sym,
                    expiry=parsed_c.expiry,
                    option_type="put",
                    strike=strike,
                    bid=p_bid,
                    ask=p_ask,
                    last=_parse_float(row.get("p_Last")),
                    volume=_parse_int(row.get("p_Volume")),
                    open_interest=_parse_int(row.get("p_Openinterest")),
                    multiplier=100.0,
                    source="nasdaq",
                )
            )
    return quotes


def fetch_deribit_quote(
    symbol: str,
    api_url: str = DEFAULT_DERIBIT_API_URL,
) -> OptionQuote | None:
    """Fetch a single Deribit USDC option quote from Deribit public API."""
    parsed = parse_option_symbol(symbol)
    if parsed is None or parsed.venue != "DERIBIT":
        return None
    url = f"{api_url.rstrip('/')}/ticker?instrument_name={quote(symbol, safe='')}"
    doc = _http_get_json(url, timeout=12)
    res = doc.get("result")
    if not isinstance(res, dict):
        return None
    idx = _parse_float(res.get("index_price"))
    raw_bid = _parse_float(res.get("best_bid_price"))
    raw_ask = _parse_float(res.get("best_ask_price"))
    raw_mark = _parse_float(res.get("mark_price"))
    # Deribit USDC option tickers quote directly in USDC.
    if raw_bid <= 0.0 or raw_ask <= 0.0:
        return None
    # Guard against BTC/ETH-denominated fallback quotes if ever returned.
    bid, ask, last = raw_bid, raw_ask, raw_mark
    if symbol.upper().startswith(("BTC_USDC-", "ETH_USDC-")) and idx > 100.0 and ask < 2.0:
        bid, ask, last = raw_bid * idx, raw_ask * idx, raw_mark * idx
    iv_raw = _parse_float(res.get("mark_iv"))
    iv_hint = (iv_raw / 100.0) if iv_raw > 1.0 else (iv_raw if iv_raw > 0.0 else None)
    return OptionQuote(
        symbol=symbol,
        venue="DERIBIT",
        underlying=parsed.underlying,
        expiry=parsed.expiry,
        option_type=parsed.option_type,
        strike=parsed.strike,
        bid=bid,
        ask=ask,
        last=last,
        volume=_parse_int((res.get("stats") or {}).get("volume")),
        open_interest=_parse_int(res.get("open_interest")),
        multiplier=1.0,
        iv_hint=iv_hint,
        source="deribit",
    )


def fetch_external_feed_quote(
    symbol: str,
    price_feed_url: str = "",
    reference_prices: dict[str, float] | None = None,
    reference_price: float | None = None,
) -> OptionQuote | None:
    """Resolve optional caller-supplied quote override via PRICE_FEED_URL / REFERENCE_PRICES."""
    parsed = parse_option_symbol(symbol)
    if parsed is None:
        return None

    if price_feed_url:
        url = (
            price_feed_url.replace("{symbol}", quote(symbol, safe=""))
            if "{symbol}" in price_feed_url
            else price_feed_url
        )
        doc = _http_get_json(url, timeout=12)
        node = doc.get(symbol) if isinstance(doc.get(symbol), dict) else doc
        bid = _parse_float(node.get("bid"))
        ask = _parse_float(node.get("ask"))
        mid = _parse_float(node.get(symbol) if not isinstance(doc.get(symbol), dict) else node.get("mid"))
        if mid <= 0.0:
            mid = _parse_float(node.get("mid") or node.get("last") or node.get("price"))
        if bid > 0.0 and ask >= bid:
            return OptionQuote(
                symbol=parsed.symbol,
                venue=parsed.venue,
                underlying=parsed.underlying,
                expiry=parsed.expiry,
                option_type=parsed.option_type,
                strike=parsed.strike,
                bid=bid,
                ask=ask,
                last=mid or 0.5 * (bid + ask),
                multiplier=parsed.multiplier,
                source="price_feed_url",
            )
        if mid > 0.0:
            half = max(0.01, mid * 0.015)
            return OptionQuote(
                symbol=parsed.symbol,
                venue=parsed.venue,
                underlying=parsed.underlying,
                expiry=parsed.expiry,
                option_type=parsed.option_type,
                strike=parsed.strike,
                bid=max(0.01, mid - half),
                ask=mid + half,
                last=mid,
                multiplier=parsed.multiplier,
                source="price_feed_url",
            )

    ref_val = (reference_prices or {}).get(symbol.upper()) or reference_price
    if ref_val is not None and math.isfinite(ref_val) and ref_val > 0.0:
        half = max(0.01, ref_val * 0.015)
        return OptionQuote(
            symbol=parsed.symbol,
            venue=parsed.venue,
            underlying=parsed.underlying,
            expiry=parsed.expiry,
            option_type=parsed.option_type,
            strike=parsed.strike,
            bid=max(0.01, ref_val - half),
            ask=ref_val + half,
            last=ref_val,
            multiplier=parsed.multiplier,
            source="reference_price",
        )
    return None
