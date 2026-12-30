"""Pure-stdlib Black-Scholes pricing, Greeks, IV solver, realized vol, and symbol/fee utilities.

Zero third-party dependencies (Python 3.13 stdlib only).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
import re

OCC_SYMBOL_RE = re.compile(r"^([A-Z]{1,6})(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
DERIBIT_OPTION_RE = re.compile(
    r"^([A-Z]+)_USDC-(\d{1,2})([A-Z]{3})(\d{2})-([0-9]+(?:d[0-9]+)?)-([CP])$"
)

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Approximate annual dividend yields for liquid US underlyings (for BS carry term q).
DIVIDEND_YIELDS: dict[str, float] = {
    "SPY": 0.013,
    "QQQ": 0.006,
    "IWM": 0.013,
    "AAPL": 0.004,
    "MSFT": 0.007,
    "META": 0.004,
    "NVDA": 0.0003,
    "TSLA": 0.0,
    "AMD": 0.0,
    "AMZN": 0.0,
    "BTC": 0.0,
    "ETH": 0.0,
}

DEFAULT_RISK_FREE_RATE = 0.042
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class ParsedOption:
    symbol: str
    venue: str  # "ALPACA_OPRA" or "DERIBIT"
    underlying: str
    expiry: date
    option_type: str  # "call" or "put"
    strike: float
    multiplier: float
    qty_decimals: int
    min_qty: float

    def dte(self, as_of: date | datetime | None = None) -> float:
        """Days to expiry (fractional when datetime given for intraday precision)."""
        if as_of is None:
            now = datetime.now(timezone.utc)
        elif isinstance(as_of, datetime):
            now = as_of if as_of.tzinfo is not None else as_of.replace(tzinfo=timezone.utc)
        else:
            return float((self.expiry - as_of).days)
        if self.venue == "DERIBIT":
            exp_dt = datetime(self.expiry.year, self.expiry.month, self.expiry.day, 8, 0, tzinfo=timezone.utc)
        else:
            # 16:00 EST / 21:00 UTC approximation is plenty accurate for DTE >= 1.
            exp_dt = datetime(self.expiry.year, self.expiry.month, self.expiry.day, 21, 0, tzinfo=timezone.utc)
        return (exp_dt - now).total_seconds() / 86400.0

    def time_to_expiry_years(self, as_of: date | datetime | None = None) -> float:
        return max(self.dte(as_of), 0.0) / 365.0


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float   # per 0.01 (1 vol point) move in sigma


def parse_option_symbol(symbol: str) -> ParsedOption | None:
    """Parse an OCC US listed option or Deribit USDC crypto option symbol."""
    raw = symbol.strip().upper()
    m = OCC_SYMBOL_RE.fullmatch(raw)
    if m:
        underlying, yy, mm, dd, cp, strike_raw = m.groups()
        try:
            expiry = date(2000 + int(yy), int(mm), int(dd))
        except ValueError:
            return None
        strike = int(strike_raw) / 1000.0
        if strike <= 0.0:
            return None
        return ParsedOption(
            symbol=raw,
            venue="ALPACA_OPRA",
            underlying=underlying,
            expiry=expiry,
            option_type="call" if cp == "C" else "put",
            strike=strike,
            multiplier=100.0,
            qty_decimals=0,
            min_qty=1.0,
        )

    m = DERIBIT_OPTION_RE.fullmatch(symbol.strip())
    if not m:
        # Handle lowercase/uppercase strike separator 'd' vs 'D'
        m = re.fullmatch(
            r"([A-Z]+)_USDC-(\d{1,2})([A-Z]{3})(\d{2})-([0-9]+(?:[dD][0-9]+)?)-([CP])",
            raw,
        )
    if m:
        underlying, dd, mon, yy, strike_str, cp = m.groups()
        month = MONTH_MAP.get(mon.upper())
        if month is None:
            return None
        try:
            expiry = date(2000 + int(yy), month, int(dd))
        except ValueError:
            return None
        strike = float(strike_str.lower().replace("d", "."))
        if strike <= 0.0:
            return None
        if underlying == "ETH":
            qty_decimals, min_qty = 1, 0.1
        else:
            qty_decimals, min_qty = 2, 0.01
        canonical = f"{underlying}_USDC-{int(dd)}{mon.upper()}{yy}-{strike_str.lower()}-{cp.upper()}"
        return ParsedOption(
            symbol=canonical,
            venue="DERIBIT",
            underlying=underlying,
            expiry=expiry,
            option_type="call" if cp.upper() == "C" else "put",
            strike=strike,
            multiplier=1.0,
            qty_decimals=qty_decimals,
            min_qty=min_qty,
        )
    return None


def norm_pdf(x: float) -> float:
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def bs_price(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    option_type: str,
    r: float = DEFAULT_RISK_FREE_RATE,
    q: float = 0.0,
) -> float:
    """Black-Scholes-Merton European option price."""
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be positive")
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"Invalid option_type: {option_type!r}")
    if t_years <= 0.0 or sigma <= 0.0:
        return max(0.0, spot - strike) if opt == "call" else max(0.0, strike - spot)

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc_q = math.exp(-q * t_years)
    disc_r = math.exp(-r * t_years)
    if opt == "call":
        return max(0.0, spot * disc_q * norm_cdf(d1) - strike * disc_r * norm_cdf(d2))
    return max(0.0, strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1))


def bs_greeks(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    option_type: str,
    r: float = DEFAULT_RISK_FREE_RATE,
    q: float = 0.0,
) -> Greeks:
    """Analytical Black-Scholes-Merton price and Greeks."""
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"Invalid option_type: {option_type!r}")
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be positive")
    if t_years <= 1e-8 or sigma <= 1e-8:
        intrinsic = max(0.0, spot - strike) if opt == "call" else max(0.0, strike - spot)
        if opt == "call":
            delta = 1.0 if spot > strike else (0.0 if spot < strike else 0.5)
        else:
            delta = -1.0 if spot < strike else (0.0 if spot > strike else -0.5)
        return Greeks(price=intrinsic, delta=delta, gamma=0.0, theta=0.0, vega=0.0)

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc_q = math.exp(-q * t_years)
    disc_r = math.exp(-r * t_years)
    pdf_d1 = norm_pdf(d1)

    if opt == "call":
        price = max(0.0, spot * disc_q * norm_cdf(d1) - strike * disc_r * norm_cdf(d2))
        delta = disc_q * norm_cdf(d1)
        theta_annual = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * strike * disc_r * norm_cdf(d2)
            + q * spot * disc_q * norm_cdf(d1)
        )
    else:
        price = max(0.0, strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1))
        delta = disc_q * (norm_cdf(d1) - 1.0)
        theta_annual = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * strike * disc_r * norm_cdf(-d2)
            - q * spot * disc_q * norm_cdf(-d1)
        )

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega_per_1pct = (spot * disc_q * pdf_d1 * sqrt_t) / 100.0
    return Greeks(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta_annual / 365.0,
        vega=vega_per_1pct,
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    option_type: str,
    r: float = DEFAULT_RISK_FREE_RATE,
    q: float = 0.0,
    low: float = 1e-4,
    high: float = 5.0,
    tol: float = 1e-6,
    max_iter: int = 80,
) -> float | None:
    """Solve Black-Scholes implied volatility using safeguarded Newton-Raphson + bisection."""
    if not (math.isfinite(market_price) and market_price > 0.0):
        return None
    if not (math.isfinite(spot) and spot > 0.0 and math.isfinite(strike) and strike > 0.0):
        return None
    if not (math.isfinite(t_years) and t_years > 1e-6):
        return None
    opt = option_type.lower()
    if opt not in ("call", "put"):
        return None

    disc_q = math.exp(-q * t_years)
    disc_r = math.exp(-r * t_years)
    if opt == "call":
        lower_bound = max(0.0, spot * disc_q - strike * disc_r)
        upper_bound = spot * disc_q
    else:
        lower_bound = max(0.0, strike * disc_r - spot * disc_q)
        upper_bound = strike * disc_r

    if market_price < lower_bound - 1e-4 or market_price > upper_bound + 1e-4:
        return None
    if market_price <= lower_bound + 1e-6:
        return None

    lo = low
    hi = high
    p_lo = bs_price(spot, strike, t_years, lo, opt, r, q) - market_price
    p_hi = bs_price(spot, strike, t_years, hi, opt, r, q) - market_price
    if p_lo > 0.0 or p_hi < 0.0:
        return None

    sigma = 0.30
    sqrt_t = math.sqrt(t_years)
    for _ in range(max_iter):
        if sigma <= lo or sigma >= hi:
            sigma = 0.5 * (lo + hi)
        val = bs_price(spot, strike, t_years, sigma, opt, r, q) - market_price
        if abs(val) <= tol or (hi - lo) <= tol:
            return sigma
        if val < 0.0:
            lo = sigma
        else:
            hi = sigma

        d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
        vega = spot * disc_q * norm_pdf(d1) * sqrt_t
        if vega > 1e-8:
            candidate = sigma - val / vega
            if lo < candidate < hi:
                sigma = candidate
                continue
        sigma = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def estimate_realized_vol(
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    bars_per_year: float = 252.0 * 26.0,
) -> float | None:
    """Annualized realized vol blending close-to-close and Parkinson high-low estimators.

    Default `bars_per_year` assumes 15-minute regular NYSE bars (26 bars/day * 252 days).
    """
    valid_closes = [c for c in closes if math.isfinite(c) and c > 0.0]
    if len(valid_closes) < 8:
        return None
    log_rets = [
        math.log(valid_closes[i] / valid_closes[i - 1])
        for i in range(1, len(valid_closes))
    ]
    n = len(log_rets)
    if n < 7:
        return None
    mean_r = sum(log_rets) / n
    var_c2c = sum((r - mean_r) ** 2 for r in log_rets) / max(1, n - 1)
    rv_c2c = math.sqrt(max(0.0, var_c2c) * bars_per_year)

    rv_park = None
    if highs and lows and len(highs) == len(lows) and len(highs) >= 8:
        terms: list[float] = []
        for h, l in zip(highs, lows):
            if math.isfinite(h) and math.isfinite(l) and h >= l > 0.0:
                hl = math.log(h / l)
                terms.append(hl * hl)
        if len(terms) >= 8:
            park_var = sum(terms) / (4.0 * math.log(2.0) * len(terms))
            rv_park = math.sqrt(max(0.0, park_var) * bars_per_year)

    if rv_park is not None and rv_park > 0.0:
        rv = 0.6 * rv_c2c + 0.4 * rv_park
    else:
        rv = rv_c2c
    return max(0.05, min(3.0, rv))


def dividend_yield_for(underlying: str) -> float:
    return DIVIDEND_YIELDS.get(underlying.upper(), 0.0)


def estimate_opra_side_fee(contracts: int, notional: float, is_sell: bool) -> float:
    """Estimated US listed option fee per side per predicted.gg fee schedule.

    $0.65/contract commission ($1.00 min/order) + ~$0.06 OCC/CAT/ORF clearing
    + small SEC/FINRA TAF on sells.
    """
    qty = max(1, int(contracts))
    comm = max(1.00, 0.65 * qty)
    reg = 0.06 * qty
    sell_fees = (0.00279 * qty + notional * 0.0000278) if is_sell else 0.0
    return comm + reg + sell_fees


def estimate_opra_roundtrip_fee(contracts: int, premium_per_share: float) -> float:
    notional = max(0.0, premium_per_share) * 100.0 * max(1, int(contracts))
    return estimate_opra_side_fee(contracts, notional, False) + estimate_opra_side_fee(contracts, notional, True)


def estimate_deribit_side_fee(coin_qty: float, spot: float, option_price: float) -> float:
    """Deribit option fee: 0.03% of underlying coin value capped at 12.5% of option premium."""
    raw = 0.0003 * max(0.0, coin_qty) * max(0.0, spot)
    cap = 0.125 * max(0.0, coin_qty) * max(0.0, option_price)
    return min(raw, cap)
