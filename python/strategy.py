"""Signal generation & Black-Scholes IV/value option contract selection.

Strategy design for MPPM(gamma=10):
  - High-conviction directional momentum + pullback alignment (EMA 8/21/50, RSI-14, z-scored return, breakout).
  - Defined-risk long-only options (calls on bullish, puts on bearish).
  - Strict liquidity, spread (penalizing >5% for predicted.gg extra spread slippage), fee-efficiency,
    delta band (0.30-0.65), DTE window (3-21), and IV/RV value filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
from typing import Any

try:
    from .market_data import BarSeries, OptionQuote
    from .pricing import (
        DEFAULT_RISK_FREE_RATE,
        Greeks,
        bs_greeks,
        bs_price,
        dividend_yield_for,
        estimate_opra_roundtrip_fee,
        estimate_realized_vol,
        implied_volatility,
        parse_option_symbol,
    )
except ImportError:
    from market_data import BarSeries, OptionQuote
    from pricing import (
        DEFAULT_RISK_FREE_RATE,
        Greeks,
        bs_greeks,
        bs_price,
        dividend_yield_for,
        estimate_opra_roundtrip_fee,
        estimate_realized_vol,
        implied_volatility,
        parse_option_symbol,
    )


@dataclass(frozen=True)
class UnderlyingSignal:
    underlying: str
    spot: float
    direction: str  # "call", "put", or "flat"
    score: float    # [-1.0, +1.0]
    rv: float
    ema_fast: float
    ema_mid: float
    ema_slow: float
    rsi: float
    breakout: bool
    reason: str


@dataclass(frozen=True)
class ScoredCandidate:
    quote: OptionQuote
    iv: float
    rv: float
    iv_rv_ratio: float
    greeks: Greeks
    fair_value: float
    dte: float
    fee_pct_roundtrip: float
    score: float
    direction: str
    signal_score: float


def _ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (period + 1.0)
    ema = values[0]
    for v in values[1:]:
        ema = v * k + ema * (1.0 - k)
    return ema


def _rsi(values: list[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        diff = values[i] - values[i - 1]
        if diff >= 0.0:
            gains += diff
        else:
            losses -= diff
    if losses <= 1e-12:
        return 100.0 if gains > 0.0 else 50.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def compute_underlying_signal(
    bars: BarSeries,
    entry_threshold: float = 0.25,
) -> UnderlyingSignal:
    """Compute directional momentum + pullback alignment + realized vol from intraday bars."""
    closes = bars.closes
    if len(closes) < 22:
        return UnderlyingSignal(
            underlying=bars.symbol,
            spot=bars.spot,
            direction="flat",
            score=0.0,
            rv=0.25,
            ema_fast=bars.spot,
            ema_mid=bars.spot,
            ema_slow=bars.spot,
            rsi=50.0,
            breakout=False,
            reason="insufficient_bars",
        )

    rv = estimate_realized_vol(closes, bars.highs, bars.lows, bars.bars_per_year) or 0.25
    ema_fast = _ema(closes[-32:], 8)
    ema_mid = _ema(closes[-48:], 21)
    ema_slow = _ema(closes[-90:], 50)
    rsi = _rsi(closes, 14)

    # Trend component: EMA fast vs mid vs slow alignment.
    trend_fm = (ema_fast - ema_mid) / ema_mid if ema_mid > 0 else 0.0
    trend_ms = (ema_mid - ema_slow) / ema_slow if ema_slow > 0 else 0.0
    bar_vol = max(0.001, rv / math.sqrt(max(1.0, bars.bars_per_year)))
    trend_score = max(-1.0, min(1.0, 0.55 * (trend_fm / (2.0 * bar_vol)) + 0.45 * (trend_ms / (3.0 * bar_vol))))

    # Short-term momentum z-score (4-bar and 12-bar returns).
    ret_4 = math.log(closes[-1] / closes[-5]) if len(closes) >= 5 and closes[-5] > 0 else 0.0
    ret_12 = math.log(closes[-1] / closes[-13]) if len(closes) >= 13 and closes[-13] > 0 else 0.0
    mom_4 = ret_4 / (bar_vol * math.sqrt(4.0))
    mom_12 = ret_12 / (bar_vol * math.sqrt(12.0))
    mom_score = max(-1.0, min(1.0, 0.5 * mom_4 + 0.5 * mom_12))

    # Breakout check against prior 16-bar window (excluding current bar).
    lookback = min(16, len(bars.highs) - 1)
    prev_high = max(bars.highs[-lookback - 1:-1]) if lookback >= 4 else closes[-1]
    prev_low = min(bars.lows[-lookback - 1:-1]) if lookback >= 4 else closes[-1]
    bull_breakout = closes[-1] > prev_high
    bear_breakout = closes[-1] < prev_low
    breakout = bull_breakout or bear_breakout

    raw = 0.45 * trend_score + 0.40 * mom_score
    if bull_breakout:
        raw += 0.20
    elif bear_breakout:
        raw -= 0.20

    # Pullback / exhaustion guard: avoid chasing extreme overbought calls or oversold puts.
    reason = "neutral"
    if raw > 0.0 and rsi > 74.0:
        raw *= 0.45
        reason = "overbought_dampened"
    elif raw < 0.0 and rsi < 26.0:
        raw *= 0.45
        reason = "oversold_dampened"
    elif 48.0 <= rsi <= 68.0 and raw > 0.0:
        raw += 0.08
        reason = "bull_aligned"
    elif 32.0 <= rsi <= 52.0 and raw < 0.0:
        raw -= 0.08
        reason = "bear_aligned"
    else:
        reason = "momentum"

    score = max(-1.0, min(1.0, raw))
    if score >= entry_threshold:
        direction = "call"
    elif score <= -entry_threshold:
        direction = "put"
    else:
        direction = "flat"

    return UnderlyingSignal(
        underlying=bars.symbol,
        spot=bars.spot,
        direction=direction,
        score=score,
        rv=rv,
        ema_fast=ema_fast,
        ema_mid=ema_mid,
        ema_slow=ema_slow,
        rsi=rsi,
        breakout=breakout,
        reason=reason,
    )


def is_valid_option_instrument(
    meta: dict[str, Any] | None,
    symbol: str,
    close_only_symbols: set[str] | None = None,
    today: date | None = None,
) -> tuple[bool, str]:
    """Strictly verify an instrument record is an active, tradable, non-expired option."""
    if close_only_symbols and symbol.upper() in close_only_symbols:
        return False, "close_only_cached"
    parsed = parse_option_symbol(symbol)
    if parsed is None:
        return False, "unparseable_option_symbol"
    ref_day = today or datetime.now(timezone.utc).date()
    if parsed.expiry <= ref_day:
        return False, "expired"
    if meta is not None:
        ac = str(meta.get("asset_class") or "").strip().lower()
        if ac != "option":
            return False, f"wrong_asset_class:{ac}"
        status = str(meta.get("status") or "").strip().lower()
        if status and status != "active":
            return False, f"status:{status}"
        if meta.get("close_only") is True:
            return False, "close_only_meta"
        if meta.get("tradable") is False:
            return False, "not_tradable"
    return True, "ok"


def filter_and_score_contract(
    quote: OptionQuote,
    signal: UnderlyingSignal,
    *,
    as_of: datetime | None = None,
    instrument_meta: dict[str, Any] | None = None,
    close_only_symbols: set[str] | None = None,
    min_dte: float = 2.0,
    max_dte: float = 21.0,
    min_bid: float = 0.25,
    max_spread_pct: float = 0.09,
    min_abs_delta: float = 0.30,
    max_abs_delta: float = 0.65,
    max_iv_rv: float = 1.65,
    breakout_max_iv_rv: float = 1.85,
    r: float = DEFAULT_RISK_FREE_RATE,
) -> ScoredCandidate | None:
    """Evaluate a single option quote with BS IV, Greeks, spread, fee, and value gates."""
    if signal.direction not in ("call", "put") or quote.option_type != signal.direction:
        return None

    now = as_of or datetime.now(timezone.utc)
    ok, _ = is_valid_option_instrument(
        instrument_meta,
        quote.symbol,
        close_only_symbols=close_only_symbols,
        today=now.date(),
    )
    if not ok:
        return None

    parsed = parse_option_symbol(quote.symbol)
    if parsed is None:
        return None
    dte = parsed.dte(now)
    if dte < min_dte or dte > max_dte:
        return None

    if quote.bid < min_bid or quote.ask <= 0.0 or quote.ask < quote.bid:
        return None
    mid = quote.mid
    if mid <= 0.0:
        return None

    spread = quote.spread
    spread_pct = quote.spread_pct
    # Strictly enforce max_spread_pct so wide low-priced options (e.g. $0.40/$0.50 = 22%) never sneak through.
    if spread_pct > max_spread_pct:
        return None

    t_years = max(dte / 365.0, 1e-5)
    q_yield = dividend_yield_for(quote.underlying)
    iv = implied_volatility(mid, signal.spot, quote.strike, t_years, quote.option_type, r=r, q=q_yield)
    if iv is None:
        if quote.iv_hint is not None and 0.05 <= quote.iv_hint <= 3.0:
            iv = quote.iv_hint
        else:
            return None

    rv = max(0.08, signal.rv)
    iv_rv_ratio = iv / rv
    allowed_iv_rv = breakout_max_iv_rv if signal.breakout else max_iv_rv
    if iv_rv_ratio > allowed_iv_rv:
        return None

    greeks = bs_greeks(signal.spot, quote.strike, t_years, iv, quote.option_type, r=r, q=q_yield)
    abs_delta = abs(greeks.delta)
    if abs_delta < min_abs_delta or abs_delta > max_abs_delta:
        return None

    # Blended fair-value volatility (55% RV + 45% IV).
    sigma_fair = max(0.08, 0.55 * rv + 0.45 * iv)
    fair_value = bs_price(signal.spot, quote.strike, t_years, sigma_fair, quote.option_type, r=r, q=q_yield)
    edge_pct = (fair_value - quote.ask) / mid if mid > 0.0 else 0.0

    # Round-trip fee efficiency (OPRA $0.65/contract hurts cheap options).
    if quote.venue == "ALPACA_OPRA":
        rt_fee = estimate_opra_roundtrip_fee(1, mid)
        fee_pct = rt_fee / (mid * 100.0)
    else:
        fee_pct = 0.0006 * signal.spot / max(mid, 1.0)
        fee_pct = min(fee_pct, 0.25)

    # Composite quality score (higher is better).
    delta_score = 1.0 - abs(abs_delta - 0.48) / 0.25  # peak at 0.48 delta
    # Strong bonus for spread <= 5% (avoids predicted.gg's 10% extra spread slippage).
    if spread_pct <= 0.05 or spread <= 0.10:
        spread_score = 1.0 - 0.5 * min(1.0, spread_pct / 0.05)
    else:
        spread_score = -0.8 * ((spread_pct - 0.05) / 0.05)
    value_score = max(-1.0, min(1.5, 1.0 - (iv_rv_ratio - 0.90) * 1.6))
    fee_score = max(-1.0, min(1.0, 1.0 - fee_pct * 40.0))  # 0.5% fee -> +0.8, 2.5% -> 0.0
    liq_score = min(1.0, math.log10(max(1, quote.open_interest + 1)) / 3.5 + 0.25 * math.log10(max(1, quote.volume + 1)) / 3.0)
    dte_score = 1.0 - abs(dte - 9.0) / 14.0  # sweet spot ~5-14 DTE

    total = (
        2.2 * abs(signal.score)
        + 1.6 * spread_score
        + 1.5 * value_score
        + 1.2 * delta_score
        + 1.0 * fee_score
        + 0.8 * liq_score
        + 0.6 * dte_score
        + 1.2 * max(-0.3, min(0.4, edge_pct))
    )
    return ScoredCandidate(
        quote=quote,
        iv=iv,
        rv=rv,
        iv_rv_ratio=iv_rv_ratio,
        greeks=greeks,
        fair_value=fair_value,
        dte=dte,
        fee_pct_roundtrip=fee_pct,
        score=total,
        direction=signal.direction,
        signal_score=signal.score,
    )


def select_best_contracts(
    quotes: list[OptionQuote],
    signal: UnderlyingSignal,
    *,
    tradable_map: dict[str, dict[str, Any]] | None = None,
    close_only_symbols: set[str] | None = None,
    as_of: datetime | None = None,
    max_spread_pct: float = 0.09,
    top_n: int = 3,
) -> list[ScoredCandidate]:
    """Score and rank matching option contracts for an underlying signal."""
    if signal.direction == "flat":
        return []
    candidates: list[ScoredCandidate] = []
    for q in quotes:
        meta = tradable_map.get(q.symbol.upper()) if tradable_map is not None else None
        # When live tradable_map is supplied, require symbol to exist on predicted.gg!
        if tradable_map is not None and meta is None:
            continue
        scored = filter_and_score_contract(
            q,
            signal,
            as_of=as_of,
            instrument_meta=meta,
            close_only_symbols=close_only_symbols,
            max_spread_pct=max_spread_pct,
        )
        if scored is not None:
            candidates.append(scored)
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_n]
