"""Risk controls, market-hours gating, sizing, exit logic, and safety guards.

Enforces every hard competition and MPPM(gamma=10) safety invariant:
  - Asset-class purity: options only (zero out-of-class fills).
  - Never cancel any order whose client_order_id (stripped, lowercased) starts with "mf1:".
  - Long-only defined-risk entries (buy to open; sell only to close held contracts).
  - Max 8% equity per position, max 24% total option premium deployed (>= 76% cash buffer).
  - Integer contract quantities >= 1 for ALPACA_OPRA; valid coin steps for Deribit.
  - Spread-aware limit pricing.
  - NYSE regular session awareness (09:30-16:00 America/New_York, holidays excluded).
  - Profit-taking (+18% to +35%), trailing stop (armed at +12%), hard stop-loss (-20%), DTE <= 1 exit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP
import math
import re
from zoneinfo import ZoneInfo

try:
    from .pricing import parse_option_symbol
except ImportError:
    from pricing import parse_option_symbol

NY_TZ = ZoneInfo("America/New_York")
NYSE_OPEN = dt_time(9, 30)
NYSE_ENTRY_CUTOFF = dt_time(15, 50)
NYSE_CLOSE = dt_time(16, 0)

# NYSE holidays covering late 2026 through 2027.
NYSE_HOLIDAYS: frozenset[date] = frozenset({
    date(2026, 12, 25),
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),
    date(2027, 7, 5),
    date(2027, 9, 6),
    date(2027, 11, 25),
    date(2027, 12, 24),
})

COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)

DEFAULT_MAX_SINGLE_FRAC = 0.08
DEFAULT_MAX_TOTAL_FRAC = 0.24
DEFAULT_MAX_POSITIONS = 3
DEFAULT_STOP_LOSS_PCT = -0.20
DEFAULT_TRAIL_ARM_PCT = 0.12
DEFAULT_TRAIL_GIVEBACK_PCT = 0.06
DEFAULT_DAILY_DD_LIMIT_PCT = -0.015


@dataclass(frozen=True)
class ExitDecision:
    should_exit: bool
    reason: str
    urgent: bool  # True for stop-loss / DTE time-stop (cross to bid), False for patient TP


def is_mf1_bind_order(client_order_id: str | None) -> bool:
    """Return True if client_order_id is a protected bind order starting with 'mf1:'."""
    if not client_order_id:
        return False
    return client_order_id.strip().lower().startswith("mf1:")


def can_cancel_order(
    client_order_id: str | None,
    *,
    asset_class: str = "option",
    symbol: str | None = None,
    extra_ids: tuple[str | None, ...] = (),
) -> bool:
    """Guard: NEVER cancel mf1: bind orders, empty client_order_id, or non-option orders."""
    coid = (client_order_id or "").strip()
    if not coid:
        return False
    for cand in (coid, *extra_ids):
        if is_mf1_bind_order(cand):
            return False
    if str(asset_class or "").strip().lower() != "option":
        return False
    if symbol is not None and parse_option_symbol(symbol) is None:
        return False
    return True


def can_cancel_order_dict(order: dict[str, object]) -> bool:
    """Strict dict-level cancel guard checking all identifier aliases and asset class."""
    coid_vals = [
        order.get("client_order_id"),
        order.get("clientOrderId"),
        order.get("tag"),
    ]
    coid = next((str(v).strip() for v in coid_vals if v is not None and str(v).strip()), "")
    extra = (
        str(order.get("client_order_id") or ""),
        str(order.get("clientOrderId") or ""),
        str(order.get("tag") or ""),
        str(order.get("id") or ""),
        str(order.get("order_id") or ""),
    )
    ac = str(order.get("asset_class") or "").strip().lower()
    sym = str(order.get("symbol") or "").strip().upper()
    if not sym:
        return False
    return can_cancel_order(coid, asset_class=ac, symbol=sym, extra_ids=extra)


def assert_option_order(asset_class: str, symbol: str) -> None:
    """Refuse any non-option order to guarantee out_of_class_fills == 0."""
    ac = str(asset_class or "").strip().lower()
    if ac != "option":
        raise ValueError(f"Refusing out-of-class order: asset_class={asset_class!r} (only 'option' allowed)")
    if parse_option_symbol(symbol) is None:
        raise ValueError(f"Refusing unparseable/non-option symbol: {symbol!r}")


def assert_long_only_order(side: str, qty: float, held_qty: float) -> None:
    """Enforce defined-risk long-only options: buy to open, sell ONLY to close held long contracts."""
    s = str(side or "").strip().lower()
    if s == "buy":
        if qty <= 0.0:
            raise ValueError(f"Buy qty must be positive, got {qty}")
        return
    if s == "sell":
        if held_qty <= 0.0:
            raise ValueError("Refusing naked short-to-open: no long position held")
        if qty <= 0.0 or qty > held_qty + 1e-9:
            raise ValueError(f"Refusing oversell: qty={qty} exceeds held_qty={held_qty}")
        return
    raise ValueError(f"Unsupported order side: {side!r}")


def format_order_tag(commit8: str, seq: int) -> str:
    c8 = str(commit8 or "").strip().lower()
    if not COMMIT8_RE.fullmatch(c8):
        raise ValueError(f"Invalid RACE_COMMIT8: {commit8!r}")
    if seq <= 0:
        raise ValueError(f"Order sequence must be positive, got {seq}")
    return f"mf1.{c8}.{seq}"


def is_nyse_regular_session(dt_utc: datetime | None = None, *, for_entry: bool = False) -> bool:
    """Return True if dt_utc falls inside NYSE regular trading hours (09:30-16:00 ET, non-holiday weekday)."""
    now = dt_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    et = now.astimezone(NY_TZ)
    if et.weekday() >= 5:
        return False
    if et.date() in NYSE_HOLIDAYS:
        return False
    t = et.time()
    end = NYSE_ENTRY_CUTOFF if for_entry else NYSE_CLOSE
    return NYSE_OPEN <= t < end


def _parse_tick(price_increment: str | float | Decimal | None) -> Decimal:
    """Parse instrument price_increment as a positive Decimal tick (default 0.01)."""
    if price_increment is None:
        return Decimal("0.01")
    try:
        tick = Decimal(str(price_increment).strip())
        if tick.is_finite() and tick > Decimal("0"):
            return tick
    except (InvalidOperation, ValueError):
        pass
    return Decimal("0.01")


def tick_decimals(price_increment: str | float | Decimal | None) -> int:
    tick = _parse_tick(price_increment).normalize()
    exp = tick.as_tuple().exponent
    return max(0, -int(exp)) if isinstance(exp, int) else 2


def round_to_tick(
    price: float,
    price_increment: str | float | Decimal | None = "0.01",
    *,
    rounding: str = ROUND_HALF_UP,
) -> float:
    """Round price to an exact multiple of price_increment using Decimal arithmetic."""
    tick = _parse_tick(price_increment)
    try:
        px = Decimal(str(round(price, 10)))
    except (InvalidOperation, ValueError):
        return float(tick)
    steps = (px / tick).quantize(Decimal("1"), rounding=rounding)
    snapped = steps * tick
    if snapped < tick:
        snapped = tick
    return float(snapped)


def format_price_for_tick(
    price: float,
    price_increment: str | float | Decimal | None = "0.01",
    *,
    rounding: str = ROUND_HALF_UP,
) -> str:
    """Format a tick-rounded price string with precision matching price_increment."""
    tick = _parse_tick(price_increment)
    rounded = round_to_tick(price, tick, rounding=rounding)
    decimals = max(2, tick_decimals(tick)) if tick < Decimal("1") else 0
    return f"{Decimal(str(rounded)):.{decimals}f}"


def round_cent(price: float) -> float:
    return round_to_tick(price, "0.01", rounding=ROUND_HALF_UP)


def compute_limit_price(
    side: str,
    bid: float,
    ask: float,
    *,
    urgent: bool = False,
    price_increment: str | float | Decimal | None = "0.01",
) -> float:
    """Spread-aware limit pricing rounded to exact instrument price_increment.

    - Buy entry: tight spread (<= $0.10 or <= 4%) joins ask for reliable fill;
      wider spread steps inside at mid + 0.25 * spread (never blindly crosses huge spreads).
    - Sell take-profit: steps inside at max(bid, mid - 0.25 * spread).
    - Sell urgent (stop-loss / DTE time-stop): hits bid to guarantee defined-risk exit.
    """
    if bid <= 0.0 or ask < bid:
        raise ValueError(f"Invalid quote bid={bid}, ask={ask}")
    tick = _parse_tick(price_increment)
    spread = ask - bid
    mid = 0.5 * (bid + ask)
    spread_pct = spread / mid if mid > 0.0 else 0.0
    s = side.strip().lower()
    if s == "buy":
        if spread <= 0.10 or spread_pct <= 0.04:
            return round_to_tick(ask, tick, rounding=ROUND_HALF_UP)
        raw = min(ask, mid + 0.25 * spread)
        ask_tick = round_to_tick(ask, tick, rounding=ROUND_DOWN)
        return min(ask_tick, round_to_tick(raw, tick, rounding=ROUND_DOWN))
    if s == "sell":
        if urgent or spread <= 0.06 or spread_pct <= 0.03:
            return round_to_tick(bid, tick, rounding=ROUND_HALF_UP)
        raw = max(bid, mid - 0.25 * spread)
        bid_tick = round_to_tick(bid, tick, rounding=ROUND_HALF_UP)
        return max(bid_tick, round_to_tick(raw, tick, rounding=ROUND_HALF_UP))
    raise ValueError(f"Unsupported side: {side!r}")


def floor_qty_str(qty: float, decimals: int) -> str:
    scale = 10 ** decimals
    val = math.floor(qty * scale + 1e-9) / scale
    if decimals == 0:
        return str(int(val))
    return f"{val:.{decimals}f}"


def compute_entry_qty(
    equity: float,
    cash: float,
    total_deployed: float,
    limit_price: float,
    symbol: str,
    *,
    max_single_frac: float = DEFAULT_MAX_SINGLE_FRAC,
    max_total_frac: float = DEFAULT_MAX_TOTAL_FRAC,
    signal_strength: float = 0.6,
) -> tuple[float, str] | None:
    """Compute safe long-only option order quantity within 8% single / 24% total premium caps."""
    parsed = parse_option_symbol(symbol)
    if parsed is None:
        return None
    if not (math.isfinite(equity) and equity > 0.0 and math.isfinite(limit_price) and limit_price > 0.0):
        return None
    if not (math.isfinite(cash) and cash > 0.0):
        return None

    # Enforce hard safety ceilings even if caller passes higher values.
    single_cap = min(max_single_frac, DEFAULT_MAX_SINGLE_FRAC) * equity
    total_cap = min(max_total_frac, DEFAULT_MAX_TOTAL_FRAC) * equity
    remaining_total = total_cap - max(0.0, total_deployed)
    if remaining_total <= 0.0:
        return None

    # Conviction scaling between 55% and 100% of single-position cap.
    scale = max(0.55, min(1.0, 0.50 + 0.50 * abs(signal_strength)))
    # Leave 1% cash buffer for OPRA commissions/fees.
    budget = min(single_cap * scale, remaining_total, cash * 0.99)
    unit_cost = limit_price * parsed.multiplier
    if unit_cost <= 0.0 or budget < unit_cost * parsed.min_qty:
        return None

    raw_qty = budget / unit_cost
    qty_text = floor_qty_str(raw_qty, parsed.qty_decimals)
    qty = float(qty_text)
    if qty < parsed.min_qty:
        return None
    if parsed.venue == "ALPACA_OPRA":
        qty_int = int(qty)
        if qty_int < 1:
            return None
        return float(qty_int), str(qty_int)
    return qty, qty_text


def adaptive_take_profit_pct(dte: float, iv_rv_ratio: float = 1.0) -> float:
    """Adaptive take-profit in [18%, 35%] tuned for theta decay & MPPM(10)."""
    if dte <= 4.0 or iv_rv_ratio >= 1.15:
        return 0.18
    if dte >= 10.0 and iv_rv_ratio <= 0.95:
        return 0.35
    return 0.25


def evaluate_position_exit(
    *,
    entry_price: float,
    mark_price: float,
    peak_return: float,
    dte: float,
    iv_rv_ratio: float = 1.0,
    stop_loss_pct: float = DEFAULT_STOP_LOSS_PCT,
    trail_arm_pct: float = DEFAULT_TRAIL_ARM_PCT,
    trail_giveback_pct: float = DEFAULT_TRAIL_GIVEBACK_PCT,
    take_profit_pct: float | None = None,
    min_exit_dte: float = 1.0,
) -> tuple[ExitDecision, float]:
    """Evaluate stop-loss, trailing stop, take-profit, and DTE time-stop.

    Returns (ExitDecision, updated_peak_return).
    Always evaluates DTE time-stop even if entry_price is missing/zero.
    """
    # 1. Time-stop before expiry to avoid pin/exercise/assignment risk (runs even if entry_price <= 0).
    if dte <= min_exit_dte:
        new_peak = peak_return
        if entry_price > 0.0 and mark_price > 0.0:
            new_peak = max(peak_return, (mark_price - entry_price) / entry_price)
        return ExitDecision(True, f"dte_stop({dte:.2f}d)", urgent=True), new_peak

    if entry_price <= 0.0 or mark_price <= 0.0:
        return ExitDecision(False, "no_price", False), peak_return

    ret = (mark_price - entry_price) / entry_price
    new_peak = max(peak_return, ret)

    # 2. Hard stop-loss (-20% premium -> <= -1.6% equity per trade).
    if ret <= stop_loss_pct:
        return ExitDecision(True, f"stop_loss({ret:+.1%})", urgent=True), new_peak

    # 3. Adaptive take-profit (+18% to +35%).
    tp = adaptive_take_profit_pct(dte, iv_rv_ratio) if take_profit_pct is None else take_profit_pct
    if ret >= tp:
        return ExitDecision(True, f"take_profit({ret:+.1%}>={tp:.0%})", urgent=False), new_peak

    # 4. Trailing stop armed after +12% peak return.
    if new_peak >= trail_arm_pct and ret <= (new_peak - trail_giveback_pct):
        return (
            ExitDecision(True, f"trailing_stop(ret={ret:+.1%},peak={new_peak:+.1%})", urgent=True),
            new_peak,
        )

    return ExitDecision(False, f"hold({ret:+.1%},peak={new_peak:+.1%})", False), new_peak


def check_daily_drawdown_halt(
    equity: float,
    day_start_equity: float,
    limit_pct: float = DEFAULT_DAILY_DD_LIMIT_PCT,
) -> bool:
    """Return True if intraday drawdown exceeds limit_pct (halt new entries, keep managing exits)."""
    if day_start_equity <= 0.0 or equity <= 0.0:
        return False
    return ((equity - day_start_equity) / day_start_equity) <= limit_pct
