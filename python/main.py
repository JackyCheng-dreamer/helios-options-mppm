"""Production-grade live options trading bot for predicted-options-all-week-01 (Python 3.13, stdlib only).

Strategy: Black-Scholes IV / Fair-Value + Liquid Momentum (defined-risk long-only options).
Venues:
  - Primary: US listed options on ALPACA_OPRA (SPY, QQQ, NVDA, TSLA, AAPL, MSFT, META, AMD, IWM, AMZN).
    Trading at least one US listed option keeps predicted.gg's signed window on the 252-day NYSE grid.
  - Optional probe: Deribit USDC crypto options (BTC_USDC, ETH_USDC) if ever listed on predicted.gg.

Required env vars (live mode only; never commit keys):
  PREDICTED_API_URL or CT_API_URL  Base URL (default "https://api.predicted.gg")
  CT_API_KEY                       API key for your bound predicted.gg agent
  RACE_COMMIT8                     First 8 hex chars of your submitted git commit SHA

Optional env vars:
  STATE_FILE                       Atomic JSON state path (default ".bot_state.json")
  UNDERLYINGS                      Comma-separated US underlyings
  TRADE_SYMBOLS                    Explicit comma-separated option symbols override
  PRICE_FEED_URL                   External JSON price endpoint override
  REFERENCE_PRICES / REFERENCE_PRICE  Caller-supplied quote overrides
  DERIBIT_API_URL                  Deribit public API base
  POLL_INTERVAL_SEC                Cycle interval seconds (default "120")
  MAX_SINGLE_FRAC                  Max single position equity fraction (capped at 0.08)
  MAX_TOTAL_FRAC                   Max total deployed equity fraction (capped at 0.24)
  MAX_POSITIONS                    Max concurrent open option positions (default "3")
  MAX_SPREAD_FRAC                  Max entry bid-ask spread / mid (default "0.09")
  ONCE                             "1" to run one cycle and exit
  DRY_RUN                          "1" to evaluate without submitting orders
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

# Support both `python3 bot/python/main.py` and package imports (`from bot.python import ...`).
_HERE = str(Path(__file__).resolve().parent)
if __package__ in (None, "") and _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from .market_data import (
        DEFAULT_DERIBIT_API_URL,
        OptionQuote,
        fetch_deribit_quote,
        fetch_external_feed_quote,
        fetch_nasdaq_option_chain,
        fetch_yahoo_bars,
        parse_reference_prices,
    )
    from .pricing import dividend_yield_for, implied_volatility, parse_option_symbol
    from .risk import (
        COMMIT8_RE,
        DEFAULT_MAX_POSITIONS,
        DEFAULT_MAX_SINGLE_FRAC,
        DEFAULT_MAX_TOTAL_FRAC,
        assert_long_only_order,
        assert_option_order,
        can_cancel_order,
        can_cancel_order_dict,
        check_daily_drawdown_halt,
        compute_entry_qty,
        compute_limit_price,
        evaluate_position_exit,
        floor_qty_str,
        format_order_tag,
        format_price_for_tick,
        is_mf1_bind_order,
        is_nyse_regular_session,
    )
    from .strategy import (
        ScoredCandidate,
        UnderlyingSignal,
        compute_underlying_signal,
        select_best_contracts,
    )
except ImportError:
    from market_data import (
        DEFAULT_DERIBIT_API_URL,
        OptionQuote,
        fetch_deribit_quote,
        fetch_external_feed_quote,
        fetch_nasdaq_option_chain,
        fetch_yahoo_bars,
        parse_reference_prices,
    )
    from pricing import dividend_yield_for, implied_volatility, parse_option_symbol
    from risk import (
        COMMIT8_RE,
        DEFAULT_MAX_POSITIONS,
        DEFAULT_MAX_SINGLE_FRAC,
        DEFAULT_MAX_TOTAL_FRAC,
        assert_long_only_order,
        assert_option_order,
        can_cancel_order,
        can_cancel_order_dict,
        check_daily_drawdown_halt,
        compute_entry_qty,
        compute_limit_price,
        evaluate_position_exit,
        floor_qty_str,
        format_order_tag,
        format_price_for_tick,
        is_mf1_bind_order,
        is_nyse_regular_session,
    )
    from strategy import (
        ScoredCandidate,
        UnderlyingSignal,
        compute_underlying_signal,
        select_best_contracts,
    )

USER_AGENT = "predicted-options-all-week-01-bot"
ASSET_CLASS = "option"
TIME_IN_FORCE = "day"
DEFAULT_UNDERLYINGS = ("SPY", "QQQ", "NVDA", "TSLA", "AAPL", "MSFT", "META", "AMD", "IWM", "AMZN")
DEFAULT_DERIBIT_UNDERLYINGS = ("BTC", "ETH")
INSTRUMENT_CACHE_TTL_SEC = 1800
STALE_ORDER_SEC = 180
TERMINAL_OR_CANCELING_STATUSES = frozenset({
    "pending_cancel",
    "cancelling",
    "canceled",
    "cancelled",
    "filled",
    "rejected",
    "expired",
})
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def parse_order_timestamp(raw: Any) -> datetime | None:
    """Parse RFC3339 string or epoch s/ms/us/ns number into UTC datetime."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            return None
        if val > 1e17:
            val /= 1e9
        elif val > 1e14:
            val /= 1e6
        elif val > 1e11:
            val /= 1e3
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        as_num = float(text)
        if math.isfinite(as_num) and as_num > 0.0:
            return parse_order_timestamp(as_num)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_float_positive(raw: Any) -> float:
    if raw is None or raw == "":
        return 0.0
    try:
        val = float(raw)
        return val if (math.isfinite(val) and val > 0.0) else 0.0
    except (TypeError, ValueError):
        return 0.0


class ApiError(RuntimeError):
    def __init__(self, status: int, path: str, body: str) -> None:
        self.status = status
        self.path = path
        self.body = body
        super().__init__(f"HTTP {status} {path}: {body[:300]}")

    @property
    def is_close_only(self) -> bool:
        lower = self.body.lower()
        return self.status in (400, 403, 422) and (
            "close_only" in lower or "close-only" in lower or "close only" in lower
        )


def install_sighup_ignore() -> None:
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except (OSError, ValueError):
            pass


def required_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError(f"Missing required environment variable: {' or '.join(names)}")


def is_close_only_error(exc: Exception) -> bool:
    if isinstance(exc, ApiError):
        return exc.is_close_only
    text = str(exc).lower()
    return ("422" in text) and ("close_only" in text or "close-only" in text or "close only" in text)


@dataclass
class PositionInfo:
    symbol: str
    qty: float = 0.0
    qty_text: str = "0"
    avg_entry_price: float = 0.0
    mark_price: float | None = None
    asset_class: str = "option"

    @property
    def market_value(self) -> float:
        parsed = parse_option_symbol(self.symbol)
        mult = parsed.multiplier if parsed else 100.0
        px = self.mark_price if (self.mark_price is not None and self.mark_price > 0.0) else self.avg_entry_price
        return abs(self.qty) * max(0.0, px) * mult


@dataclass
class PersistentState:
    seq: int = 0
    peak_returns: dict[str, float] = field(default_factory=dict)
    pending_exits: dict[str, dict[str, Any]] = field(default_factory=dict)
    close_only_symbols: set[str] = field(default_factory=set)
    close_failed_symbols: set[str] = field(default_factory=set)
    day_start_date: str = ""
    day_start_equity: float = 0.0
    last_entry_ts: float = 0.0
    deribit_listed: bool = False
    deribit_checked_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "peak_returns": {k: round(float(v), 6) for k, v in sorted(self.peak_returns.items())},
            "pending_exits": self.pending_exits,
            "close_only_symbols": sorted(self.close_only_symbols),
            "close_failed_symbols": sorted(self.close_failed_symbols),
            "day_start_date": self.day_start_date,
            "day_start_equity": float(self.day_start_equity),
            "last_entry_ts": float(self.last_entry_ts),
            "deribit_listed": bool(self.deribit_listed),
            "deribit_checked_ts": float(self.deribit_checked_ts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersistentState:
        return cls(
            seq=int(data.get("seq") or 0),
            peak_returns={str(k).upper(): float(v) for k, v in (data.get("peak_returns") or {}).items()},
            pending_exits={str(k).upper(): dict(v) for k, v in (data.get("pending_exits") or {}).items() if isinstance(v, dict)},
            close_only_symbols={str(s).upper() for s in (data.get("close_only_symbols") or [])},
            close_failed_symbols={str(s).upper() for s in (data.get("close_failed_symbols") or [])},
            day_start_date=str(data.get("day_start_date") or ""),
            day_start_equity=float(data.get("day_start_equity") or 0.0),
            last_entry_ts=float(data.get("last_entry_ts") or 0.0),
            deribit_listed=bool(data.get("deribit_listed", False)),
            deribit_checked_ts=float(data.get("deribit_checked_ts") or 0.0),
        )


def load_state(path: Path) -> PersistentState:
    if not path.exists():
        return PersistentState(seq=int(time.time()))
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            st = PersistentState.from_dict(raw)
            st.seq = max(st.seq, int(time.time()))
            return st
    except (OSError, ValueError, TypeError) as exc:
        print(f"[warn] failed to load state {path}: {exc}; starting fresh", file=sys.stderr)
    return PersistentState(seq=int(time.time()))


def save_state_atomic(path: Path, state: PersistentState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".bot_state.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class BotConfig:
    base_url: str = "https://api.predicted.gg"
    api_key: str = ""
    commit8: str = "00000000"
    underlyings: list[str] = field(default_factory=lambda: list(DEFAULT_UNDERLYINGS))
    trade_symbols: list[str] = field(default_factory=list)
    state_file: Path = field(default_factory=lambda: Path(".bot_state.json"))
    poll_interval_sec: int = 120
    max_single_frac: float = DEFAULT_MAX_SINGLE_FRAC
    max_total_frac: float = DEFAULT_MAX_TOTAL_FRAC
    max_positions: int = DEFAULT_MAX_POSITIONS
    max_spread_pct: float = 0.09
    entry_cooldown_sec: int = 120
    price_feed_url: str = ""
    deribit_api_url: str = DEFAULT_DERIBIT_API_URL
    reference_prices: dict[str, float] = field(default_factory=dict)
    reference_price: float | None = None
    dry_run: bool = False
    once: bool = False


class PredictedClient:
    """Thin stdlib HTTP client for predicted.gg OpenAPI endpoints."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: int = 30,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        verb = method.upper()
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        attempts = max(1, int(max_attempts))
        for attempt in range(attempts):
            req = Request(
                url,
                data=data,
                method=verb,
                headers={
                    "Accept": "application/json",
                    "User-Agent": USER_AGENT,
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
            )
            try:
                with urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                retry_allowed = (
                    (exc.code == 429)
                    or (verb in ("GET", "DELETE") and exc.code in TRANSIENT_HTTP_STATUSES)
                )
                if retry_allowed and attempt + 1 < attempts:
                    retry_after = 0.0
                    try:
                        hdr = exc.headers.get("Retry-After") if exc.headers else None
                        if hdr is not None:
                            retry_after = min(10.0, max(0.0, float(hdr)))
                    except (TypeError, ValueError):
                        retry_after = 0.0
                    delay = retry_after if retry_after > 0.0 else min(4.0, 0.5 * (2 ** attempt))
                    time.sleep(delay)
                    continue
                raise ApiError(exc.code, path, body) from exc
            except (URLError, TimeoutError, OSError):
                if verb in ("GET", "DELETE") and attempt + 1 < attempts:
                    time.sleep(min(4.0, 0.5 * (2 ** attempt)))
                    continue
                raise
        raise RuntimeError(f"Unreachable retry exit for {verb} {path}")

    def get_account(self) -> dict[str, Any]:
        return self.request("GET", "/v1/account")

    def get_positions(self) -> list[PositionInfo]:
        doc = self.request("GET", "/v1/positions")
        out: list[PositionInfo] = []
        for item in doc.get("items") or []:
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym:
                continue
            raw_qty = item.get("qty") or 0
            # predicted.gg Position schema uses `avg_cost`.
            raw_entry = (
                item.get("avg_cost")
                or item.get("avg_entry_price")
                or item.get("entry_price")
                or 0
            )
            raw_mark = item.get("mark_price")
            out.append(
                PositionInfo(
                    symbol=sym,
                    qty=float(raw_qty),
                    qty_text=str(raw_qty),
                    avg_entry_price=_parse_float_positive(raw_entry),
                    mark_price=_parse_float_positive(raw_mark) if raw_mark is not None else None,
                    asset_class=str(item.get("asset_class") or "option").lower(),
                )
            )
        return out

    def get_open_orders(self, max_pages: int = 10) -> tuple[list[dict[str, Any]], bool]:
        """Paginate GET /v1/orders?status=open&limit=500. Returns (orders, ok)."""
        out: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(max_pages):
            path = "/v1/orders?status=open&limit=500"
            if cursor:
                path += f"&cursor={quote(cursor, safe='')}"
            try:
                doc = self.request("GET", path)
            except Exception as exc:
                log(f"[error] get_open_orders failed ({path}): {exc}")
                return out, False
            items = doc.get("items")
            if isinstance(items, list):
                out.extend(item for item in items if isinstance(item, dict))
            next_cur = doc.get("next_cursor")
            if not doc.get("has_more") or not next_cur or str(next_cur) == cursor:
                break
            cursor = str(next_cur)
        return out, True

    def cancel_order(
        self,
        order_id: str,
        client_order_id: str,
        *,
        asset_class: str = "option",
        symbol: str | None = None,
        extra_ids: tuple[str | None, ...] = (),
    ) -> bool:
        """NEVER cancel any mf1: bind order, empty client_order_id, or non-option order."""
        if not can_cancel_order(client_order_id, asset_class=asset_class, symbol=symbol, extra_ids=extra_ids):
            return False
        if not order_id:
            return False
        try:
            self.request("DELETE", f"/v1/orders/{quote(order_id, safe='')}")
            return True
        except Exception:
            return False

    def list_active_options(self, underlying: str, max_pages: int = 40) -> tuple[dict[str, dict[str, Any]], bool]:
        """Paginate /v1/instruments?asset_class=option&underlying=<SYM>&limit=500. Returns (map, ok)."""
        out: dict[str, dict[str, Any]] = {}
        cursor = ""
        today_str = datetime.now(timezone.utc).date().isoformat()
        for _ in range(max_pages):
            path = f"/v1/instruments?asset_class=option&underlying={quote(underlying, safe='')}&limit=500"
            if cursor:
                path += f"&cursor={quote(cursor, safe='')}"
            try:
                doc = self.request("GET", path)
            except Exception as exc:
                log(f"[warn] list_active_options failed for {underlying}: {exc}")
                return out, False
            items = doc.get("items") or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if str(item.get("asset_class") or "").lower() != "option":
                    continue
                sym = str(item.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                status = str(item.get("status") or "").lower()
                if status and status != "active":
                    continue
                if item.get("close_only") is True:
                    continue
                parsed = parse_option_symbol(sym)
                if parsed is not None and parsed.expiry.isoformat() <= today_str:
                    continue
                out[sym] = item
            next_cur = doc.get("next_cursor")
            if not doc.get("has_more") or not next_cur or str(next_cur) == cursor:
                break
            cursor = str(next_cur)
        return out, True

    def place_option_order(
        self,
        *,
        client_order_id: str,
        symbol: str,
        side: str,
        qty_text: str,
        limit_price: float,
        held_qty: float,
        price_increment: str | float | None = "0.01",
        asset_class: str = ASSET_CLASS,
        time_in_force: str = TIME_IN_FORCE,
    ) -> dict[str, Any]:
        assert_option_order(asset_class, symbol)
        assert_long_only_order(side, float(qty_text), held_qty)
        payload = {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": ASSET_CLASS,
            "side": side.lower(),
            "type": "limit",
            "qty": qty_text,
            "limit_price": format_price_for_tick(limit_price, price_increment),
            "time_in_force": time_in_force,
        }
        return self.request("POST", "/v1/orders", payload=payload)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}")


class OptionsBot:
    def __init__(
        self,
        config: BotConfig,
        state: PersistentState,
        client: PredictedClient | None = None,
    ) -> None:
        self.config = config
        self.state = state
        self.client = client
        self._instrument_cache: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}

    def _next_order_tag(self) -> str:
        self.state.seq = max(self.state.seq + 1, int(time.time()))
        return format_order_tag(self.config.commit8, self.state.seq)

    def _get_tradable_map(self, underlying: str) -> dict[str, dict[str, Any]] | None:
        if self.client is None or self.config.dry_run:
            return None
        now = time.time()
        cached = self._instrument_cache.get(underlying)
        if cached is not None and (now - cached[0]) < INSTRUMENT_CACHE_TTL_SEC:
            return cached[1]
        data, ok = self.client.list_active_options(underlying)
        # Do NOT cache failed or empty results for 30 minutes.
        if ok and data:
            self._instrument_cache[underlying] = (now, data)
        return data

    def _probe_deribit_available(self) -> bool:
        if self.client is None or self.config.dry_run:
            return False
        now = time.time()
        if (now - self.state.deribit_checked_ts) < INSTRUMENT_CACHE_TTL_SEC:
            return self.state.deribit_listed
        found = False
        all_ok = True
        for sym in DEFAULT_DERIBIT_UNDERLYINGS:
            found_map, ok = self.client.list_active_options(sym, max_pages=1)
            if not ok:
                all_ok = False
                continue
            if found_map:
                found = True
                break
        if all_ok or found:
            self.state.deribit_listed = found
            self.state.deribit_checked_ts = now
        if not found and all_ok:
            log("Deribit probe: 0 crypto option contracts listed on predicted.gg (fail-safe to US OPRA)")
        return found

    def _cancel_stale_open_orders(
        self,
        open_orders: list[dict[str, Any]],
        now: datetime | None = None,
    ) -> set[str]:
        canceled_ids: set[str] = set()
        if self.client is None or self.config.dry_run:
            return canceled_ids
        ref_now = now or datetime.now(timezone.utc)
        for order in open_orders:
            if not can_cancel_order_dict(order):
                continue
            if order.get("cancel_requested") is True:
                continue
            status = str(order.get("status") or "").strip().lower()
            if status in TERMINAL_OR_CANCELING_STATUSES:
                continue
            coid = str(order.get("client_order_id") or order.get("clientOrderId") or order.get("tag") or "")
            oid = str(order.get("id") or order.get("order_id") or "")
            ac = str(order.get("asset_class") or "").strip().lower()
            sym = str(order.get("symbol") or "").strip().upper()
            extra = (
                str(order.get("client_order_id") or ""),
                str(order.get("clientOrderId") or ""),
                str(order.get("tag") or ""),
                str(order.get("id") or ""),
                str(order.get("order_id") or ""),
            )
            ts_raw = (
                order.get("accepted_at")
                or order.get("created_at")
                or order.get("submitted_at")
                or order.get("updated_at")
            )
            dt = parse_order_timestamp(ts_raw)
            age_sec = (ref_now - dt).total_seconds() if dt is not None else 0.0
            if age_sec >= STALE_ORDER_SEC and oid:
                if self.client.cancel_order(oid, coid, asset_class=ac, symbol=sym, extra_ids=extra):
                    canceled_ids.add(oid)
                    log(f"canceled stale order {oid} ({coid}, age={age_sec:.0f}s)")
        return canceled_ids

    def _sync_pending_exits(self, positions: dict[str, PositionInfo]) -> None:
        """Clear pending_exits & close_failed flags once position is flat."""
        for sym in list(self.state.pending_exits.keys()):
            pos = positions.get(sym)
            if pos is None or pos.qty <= 0.0:
                self.state.pending_exits.pop(sym, None)
                self.state.peak_returns.pop(sym, None)
                self.state.close_failed_symbols.discard(sym)
        for sym in list(self.state.close_failed_symbols):
            pos = positions.get(sym)
            if pos is None or pos.qty <= 0.0:
                self.state.close_failed_symbols.discard(sym)

    def _lookup_quote(self, symbol: str, chains: dict[str, list[OptionQuote]]) -> OptionQuote | None:
        sym_u = symbol.upper()
        override = fetch_external_feed_quote(
            symbol,
            price_feed_url=self.config.price_feed_url,
            reference_prices=self.config.reference_prices,
            reference_price=self.config.reference_price,
        )
        if override is not None:
            return override
        parsed = parse_option_symbol(symbol)
        if parsed is not None and parsed.venue == "DERIBIT":
            try:
                return fetch_deribit_quote(symbol, self.config.deribit_api_url)
            except Exception as exc:
                log(f"deribit quote error {symbol}: {exc}")
                return None
        for q_list in chains.values():
            for q in q_list:
                if q.symbol.upper() == sym_u:
                    return q
        return None

    def _handle_exits(
        self,
        positions: dict[str, PositionInfo],
        chains: dict[str, list[OptionQuote]],
        signals: dict[str, UnderlyingSignal],
        now: datetime,
        open_sell_symbols: set[str] | None = None,
        tradable_maps: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        open_sells = open_sell_symbols or set()
        tmaps = tradable_maps or {}
        for sym, pos in list(positions.items()):
            if pos.qty <= 0.0:
                continue
            if sym in open_sells:
                # A sell exit order is already working on the book; avoid duplicate sells.
                continue
            parsed = parse_option_symbol(sym)
            if parsed is None:
                continue
            if parsed.venue == "ALPACA_OPRA" and not is_nyse_regular_session(now, for_entry=False):
                continue

            quote = self._lookup_quote(sym, chains)
            mark = (
                quote.mid
                if (quote is not None and quote.mid > 0.0)
                else (pos.mark_price if (pos.mark_price and pos.mark_price > 0.0) else pos.avg_entry_price)
            )
            if mark <= 0.0:
                continue

            dte = parsed.dte(now)
            sig = signals.get(parsed.underlying)
            iv_rv = 1.0
            if sig is not None and sig.rv > 0.0 and sig.spot > 0.0:
                iv = implied_volatility(
                    mark,
                    sig.spot,
                    parsed.strike,
                    max(dte / 365.0, 1e-5),
                    parsed.option_type,
                    q=dividend_yield_for(parsed.underlying),
                )
                if iv is not None:
                    iv_rv = iv / max(0.08, sig.rv)

            prev_peak = self.state.peak_returns.get(sym, 0.0)
            latched = sym in self.state.pending_exits
            if latched:
                decision_exit = True
                reason = str(self.state.pending_exits[sym].get("reason") or "pending_exit")
                urgent = True
                new_peak = prev_peak
            else:
                decision, new_peak = evaluate_position_exit(
                    entry_price=pos.avg_entry_price,
                    mark_price=mark,
                    peak_return=prev_peak,
                    dte=dte,
                    iv_rv_ratio=iv_rv,
                )
                self.state.peak_returns[sym] = new_peak
                decision_exit = decision.should_exit
                reason = decision.reason
                urgent = decision.urgent

            if not decision_exit:
                continue

            meta = (tmaps.get(parsed.underlying) or {}).get(sym) or {}
            price_inc = meta.get("price_increment") or "0.01"
            bid = quote.bid if (quote is not None and quote.bid > 0.0) else mark * 0.98
            ask = quote.ask if (quote is not None and quote.ask >= bid) else mark * 1.02
            limit_px = compute_limit_price("sell", bid, ask, urgent=urgent, price_increment=price_inc)
            sell_qty_text = floor_qty_str(pos.qty, parsed.qty_decimals)
            if float(sell_qty_text) <= 0.0:
                continue
            tag = self._next_order_tag()

            if self.config.dry_run or self.client is None:
                log(f"[dry-run] EXIT {sell_qty_text} {sym} @ {format_price_for_tick(limit_px, price_inc)} ({reason}) tag={tag}")
                continue

            # Latch pending_exits & seq BEFORE sending so retries never double-open or reuse a tag.
            self.state.pending_exits[sym] = {"reason": reason, "ts": time.time(), "tag": tag}
            save_state_atomic(self.config.state_file, self.state)
            try:
                resp = self.client.place_option_order(
                    client_order_id=tag,
                    symbol=sym,
                    side="sell",
                    qty_text=sell_qty_text,
                    limit_price=limit_px,
                    held_qty=pos.qty,
                    price_increment=price_inc,
                )
                oid = (resp.get("receipt") or {}).get("order_id") or (resp.get("order") or {}).get("id") or ""
                log(f"EXIT {sell_qty_text} {sym} @ {format_price_for_tick(limit_px, price_inc)} ({reason}) tag={tag} order={oid}")
            except Exception as exc:
                if is_close_only_error(exc):
                    self.state.close_only_symbols.add(sym)
                self.state.close_failed_symbols.add(sym)
                save_state_atomic(self.config.state_file, self.state)
                log(f"[error] CLOSE FAILED {sym}: {exc} (new entries BLOCKED until flat)")

    def run_cycle(self, now: datetime | None = None) -> dict[str, Any]:
        ts_now = now or datetime.now(timezone.utc)
        nyse_open = is_nyse_regular_session(ts_now, for_entry=False)
        nyse_entry_ok = is_nyse_regular_session(ts_now, for_entry=True)

        summary: dict[str, Any] = {
            "ts": ts_now.isoformat(),
            "nyse_open": nyse_open,
            "nyse_entry_ok": nyse_entry_ok,
            "dry_run": self.config.dry_run,
            "signals": {},
            "candidates": [],
            "orders": [],
            "status": "ok",
        }

        equity = 100000.0
        cash = 100000.0
        positions: dict[str, PositionInfo] = {}
        open_orders: list[dict[str, Any]] = []
        open_orders_ok = True

        if self.client is not None and not self.config.dry_run:
            acct = self.client.get_account()
            equity = float(acct.get("equity") or 0.0)
            cash = float(acct.get("cash") or equity)
            if not (math.isfinite(equity) and equity > 0.0):
                raise RuntimeError("Account equity unavailable or non-positive")
            pos_list = self.client.get_positions()
            positions = {p.symbol: p for p in pos_list if p.asset_class == "option" and p.qty > 0.0}
            open_orders, open_orders_ok = self.client.get_open_orders()
            canceled_order_ids: set[str] = set()
            if open_orders_ok:
                canceled_order_ids = self._cancel_stale_open_orders(open_orders, now=ts_now)
            self._sync_pending_exits(positions)

            today_key = ts_now.date().isoformat()
            if self.state.day_start_date != today_key or self.state.day_start_equity <= 0.0:
                self.state.day_start_date = today_key
                self.state.day_start_equity = equity
            save_state_atomic(self.config.state_file, self.state)

            deribit_ok = self._probe_deribit_available()
            if not nyse_open and not deribit_ok:
                summary["status"] = "idle_outside_market_hours"
                log("NYSE regular session closed and no Deribit options listed; idling cleanly.")
                return summary
        else:
            canceled_order_ids = set()
            self._sync_pending_exits(positions)

        if not open_orders_ok:
            summary["status"] = "open_orders_fetch_failed"
            log("open orders fetch failed; skipping new buys and exits for this cycle (fail-closed)")
            return summary

        # Filter open orders strictly: exclude mf1: bind order, already-canceled orders, and non-option symbols.
        open_option_orders: list[dict[str, Any]] = []
        for order in open_orders:
            oid = str(order.get("id") or order.get("order_id") or "")
            if oid and oid in canceled_order_ids:
                continue
            extra_ids = (
                order.get("client_order_id"),
                order.get("clientOrderId"),
                order.get("tag"),
                order.get("id"),
                order.get("order_id"),
            )
            if any(is_mf1_bind_order(str(x)) for x in extra_ids if x):
                continue
            status = str(order.get("status") or "").strip().lower()
            if status in TERMINAL_OR_CANCELING_STATUSES:
                continue
            ac = str(order.get("asset_class") or "").strip().lower()
            sym_u = str(order.get("symbol") or "").strip().upper()
            if ac != "option" or parse_option_symbol(sym_u) is None:
                continue
            open_option_orders.append(order)

        open_buy_orders = [o for o in open_option_orders if str(o.get("side") or "").strip().lower() == "buy"]
        open_buy_symbols = {str(o.get("symbol") or "").strip().upper() for o in open_buy_orders}
        open_sell_symbols = {
            str(o.get("symbol") or "").strip().upper()
            for o in open_option_orders
            if str(o.get("side") or "").strip().lower() == "sell"
        }

        # Fetch bars + signals + chains for US underlyings.
        signals: dict[str, UnderlyingSignal] = {}
        chains: dict[str, list[OptionQuote]] = {}
        tradable_maps: dict[str, dict[str, dict[str, Any]]] = {}
        all_candidates: list[ScoredCandidate] = []

        for sym in self.config.underlyings:
            try:
                bars = fetch_yahoo_bars(sym)
            except Exception as exc:
                log(f"bars error {sym}: {exc}")
                continue
            if bars is None:
                continue
            sig = compute_underlying_signal(bars)
            signals[sym] = sig
            summary["signals"][sym] = {
                "spot": round(sig.spot, 2),
                "dir": sig.direction,
                "score": round(sig.score, 3),
                "rv": round(sig.rv, 3),
                "rsi": round(sig.rsi, 1),
                "breakout": sig.breakout,
            }
            need_chain = (sig.direction != "flat") or any(
                parse_option_symbol(p) is not None and parse_option_symbol(p).underlying == sym  # type: ignore[union-attr]
                for p in positions
            )
            if not need_chain:
                continue
            try:
                chain = fetch_nasdaq_option_chain(sym, today=ts_now.date(), min_dte=3, max_dte=21)
            except Exception as exc:
                log(f"chain error {sym}: {exc}")
                continue
            chains[sym] = chain
            tradable_map = self._get_tradable_map(sym)
            if tradable_map:
                tradable_maps[sym] = tradable_map
            scored = select_best_contracts(
                chain,
                sig,
                tradable_map=tradable_map,
                close_only_symbols=self.state.close_only_symbols,
                as_of=ts_now,
                max_spread_pct=self.config.max_spread_pct,
                top_n=2,
            )
            all_candidates.extend(scored)

        # Exit management always runs BEFORE any new entries.
        self._handle_exits(
            positions,
            chains,
            signals,
            ts_now,
            open_sell_symbols=open_sell_symbols,
            tradable_maps=tradable_maps,
        )

        # Gate new entries strictly.
        all_candidates.sort(key=lambda c: c.score, reverse=True)
        for c in all_candidates[:6]:
            summary["candidates"].append(
                {
                    "symbol": c.quote.symbol,
                    "underlying": c.quote.underlying,
                    "type": c.quote.option_type,
                    "bid": round(c.quote.bid, 2),
                    "ask": round(c.quote.ask, 2),
                    "spread_pct": round(c.quote.spread_pct, 4),
                    "delta": round(c.greeks.delta, 3),
                    "iv": round(c.iv, 3),
                    "rv": round(c.rv, 3),
                    "iv_rv": round(c.iv_rv_ratio, 3),
                    "dte": round(c.dte, 1),
                    "fee_rt_pct": round(c.fee_pct_roundtrip, 4),
                    "score": round(c.score, 3),
                }
            )

        if self.state.close_failed_symbols:
            summary["status"] = "blocked_close_failed"
            log(f"open blocked: close_failed_symbols={sorted(self.state.close_failed_symbols)}")
            return summary

        if check_daily_drawdown_halt(equity, self.state.day_start_equity):
            summary["status"] = "halted_daily_drawdown"
            log(f"daily drawdown halt active: equity={equity:.2f} day_start={self.state.day_start_equity:.2f}")
            return summary

        if not self.config.dry_run and not nyse_entry_ok:
            summary["status"] = "no_new_entries_session_cutoff"
            return summary

        if (time.time() - self.state.last_entry_ts) < self.config.entry_cooldown_sec and not self.config.dry_run:
            summary["status"] = "cooldown"
            return summary

        # Reserve open BUY limit notionals against total_deployed and cash.
        reserved_buy_notional = 0.0
        open_buy_underlyings: set[str] = set()
        for o in open_buy_orders:
            osym = str(o.get("symbol") or "").strip().upper()
            oparsed = parse_option_symbol(osym)
            if oparsed is None:
                continue
            open_buy_underlyings.add(oparsed.underlying)
            qty_total = _parse_float_positive(o.get("qty"))
            qty_filled = _parse_float_positive(o.get("filled_qty"))
            rem_qty = max(0.0, qty_total - qty_filled)
            lpx = _parse_float_positive(o.get("limit_price") or o.get("avg_fill_price"))
            reserved_buy_notional += rem_qty * lpx * oparsed.multiplier

        total_deployed = sum(p.market_value for p in positions.values()) + reserved_buy_notional
        cash = max(0.0, cash - reserved_buy_notional)
        held_underlyings = {
            parse_option_symbol(s).underlying  # type: ignore[union-attr]
            for s in positions
            if parse_option_symbol(s) is not None
        } | open_buy_underlyings
        occupied_symbols = set(positions.keys()) | open_buy_symbols
        slots_left = max(0, self.config.max_positions - len(occupied_symbols))

        if slots_left <= 0:
            summary["status"] = "max_positions_reached"
            return summary

        for cand in all_candidates:
            if slots_left <= 0:
                break
            sym = cand.quote.symbol.upper()
            if sym in occupied_symbols or sym in self.state.close_only_symbols:
                continue
            if cand.quote.underlying in held_underlyings:
                continue

            meta = (tradable_maps.get(cand.quote.underlying) or {}).get(sym) or {}
            price_inc = meta.get("price_increment") or "0.01"
            limit_px = compute_limit_price("buy", cand.quote.bid, cand.quote.ask, urgent=False, price_increment=price_inc)
            sized = compute_entry_qty(
                equity=equity,
                cash=cash,
                total_deployed=total_deployed,
                limit_price=limit_px,
                symbol=sym,
                max_single_frac=self.config.max_single_frac,
                max_total_frac=self.config.max_total_frac,
                signal_strength=cand.signal_score,
            )
            if sized is None:
                continue
            qty_num, qty_text = sized
            tag = self._next_order_tag()
            notional = qty_num * limit_px * cand.quote.multiplier

            if self.config.dry_run or self.client is None:
                order_info = {
                    "side": "buy",
                    "symbol": sym,
                    "qty": qty_text,
                    "limit_price": limit_px,
                    "notional": round(notional, 2),
                    "tag": tag,
                    "score": round(cand.score, 3),
                }
                summary["orders"].append(order_info)
                log(
                    f"[dry-run] BUY {qty_text} {sym} @ ${format_price_for_tick(limit_px, price_inc)} "
                    f"(${notional:,.0f}, {notional / equity:.1%} eq, delta={cand.greeks.delta:+.2f}, "
                    f"iv/rv={cand.iv_rv_ratio:.2f}, spr={cand.quote.spread_pct:.1%}) tag={tag}"
                )
                total_deployed += notional
                cash -= notional
                held_underlyings.add(cand.quote.underlying)
                occupied_symbols.add(sym)
                slots_left -= 1
                continue

            # Persist seq BEFORE POST /v1/orders so restarts never reuse a client_order_id.
            save_state_atomic(self.config.state_file, self.state)
            try:
                resp = self.client.place_option_order(
                    client_order_id=tag,
                    symbol=sym,
                    side="buy",
                    qty_text=qty_text,
                    limit_price=limit_px,
                    held_qty=0.0,
                    price_increment=price_inc,
                )
                oid = (resp.get("receipt") or {}).get("order_id") or (resp.get("order") or {}).get("id") or ""
                log(
                    f"BUY {qty_text} {sym} @ ${format_price_for_tick(limit_px, price_inc)} (${notional:,.0f}) "
                    f"tag={tag} order={oid}"
                )
                summary["orders"].append({"side": "buy", "symbol": sym, "qty": qty_text, "limit_price": limit_px, "tag": tag, "order_id": oid})
                self.state.last_entry_ts = time.time()
                total_deployed += notional
                cash -= notional
                held_underlyings.add(cand.quote.underlying)
                occupied_symbols.add(sym)
                slots_left -= 1
                save_state_atomic(self.config.state_file, self.state)
            except Exception as exc:
                if is_close_only_error(exc):
                    self.state.close_only_symbols.add(sym)
                    save_state_atomic(self.config.state_file, self.state)
                    log(f"[warn] HTTP 422 close_only persisted for {sym}")
                else:
                    log(f"[error] BUY {sym} refused: {exc}")

        if not self.config.dry_run:
            save_state_atomic(self.config.state_file, self.state)
        return summary


def build_config_from_env(argv: list[str] | None = None) -> BotConfig:
    parser = argparse.ArgumentParser(description="predicted-options-all-week-01 live options bot")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate signals & sizing without sending orders")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    parser.add_argument("--state-file", default="", help="Override STATE_FILE path")
    args = parser.parse_args(argv)

    dry_run = bool(args.dry_run or os.environ.get("DRY_RUN", "") == "1")
    once = bool(args.once or os.environ.get("ONCE", "") == "1" or dry_run)
    base_url = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    if dry_run:
        api_key = ""
        commit8_raw = os.environ.get("RACE_COMMIT8", "").strip().lower()
        commit8 = commit8_raw if COMMIT8_RE.fullmatch(commit8_raw) else "deadbeef"
    else:
        api_key = required_env("CT_API_KEY")
        commit8 = required_env("RACE_COMMIT8").lower()
        if not COMMIT8_RE.fullmatch(commit8):
            raise RuntimeError("RACE_COMMIT8 must be exactly 8 hex characters from your submitted commit SHA")

    underlyings_raw = os.environ.get("UNDERLYINGS", "").strip()
    underlyings = (
        [s.strip().upper() for s in underlyings_raw.split(",") if s.strip()]
        if underlyings_raw
        else list(DEFAULT_UNDERLYINGS)
    )
    trade_symbols = [
        s.strip()
        for s in os.environ.get("TRADE_SYMBOLS", "").split(",")
        if s.strip()
    ]
    state_path = Path(args.state_file or os.environ.get("STATE_FILE", "").strip() or ".bot_state.json")
    ref_single_raw = os.environ.get("REFERENCE_PRICE", "").strip()
    ref_single = float(ref_single_raw) if ref_single_raw else None
    if ref_single is not None and (not math.isfinite(ref_single) or ref_single <= 0.0):
        raise RuntimeError("REFERENCE_PRICE must be a positive number")

    return BotConfig(
        base_url=base_url,
        api_key=api_key,
        commit8=commit8,
        underlyings=underlyings,
        trade_symbols=trade_symbols,
        state_file=state_path,
        poll_interval_sec=max(15, int(os.environ.get("POLL_INTERVAL_SEC", "120"))),
        max_single_frac=min(DEFAULT_MAX_SINGLE_FRAC, max(0.01, float(os.environ.get("MAX_SINGLE_FRAC", str(DEFAULT_MAX_SINGLE_FRAC))))),
        max_total_frac=min(DEFAULT_MAX_TOTAL_FRAC, max(0.02, float(os.environ.get("MAX_TOTAL_FRAC", str(DEFAULT_MAX_TOTAL_FRAC))))),
        max_positions=max(1, min(6, int(os.environ.get("MAX_POSITIONS", str(DEFAULT_MAX_POSITIONS))))),
        max_spread_pct=min(0.12, max(0.02, float(os.environ.get("MAX_SPREAD_FRAC", "0.09")))),
        price_feed_url=os.environ.get("PRICE_FEED_URL", "").strip(),
        deribit_api_url=os.environ.get("DERIBIT_API_URL", "").strip() or DEFAULT_DERIBIT_API_URL,
        reference_prices=parse_reference_prices(),
        reference_price=ref_single,
        dry_run=dry_run,
        once=once,
    )


def main(argv: list[str] | None = None) -> int:
    install_sighup_ignore()
    config = build_config_from_env(argv)
    state = load_state(config.state_file)
    client = None if config.dry_run else PredictedClient(config.base_url, config.api_key)
    bot = OptionsBot(config=config, state=state, client=client)

    log(
        f"Starting predicted-options-all-week-01 bot "
        f"(mode={'dry-run' if config.dry_run else 'live'}, commit8={config.commit8}, "
        f"underlyings={','.join(config.underlyings)}, max_single={config.max_single_frac:.0%}, "
        f"max_total={config.max_total_frac:.0%}, state={config.state_file})"
    )

    while True:
        try:
            summary = bot.run_cycle()
            if config.dry_run:
                print(json.dumps(summary, indent=2))
        except Exception as exc:
            log(f"cycle error: {exc}")
        if config.once:
            break
        time.sleep(config.poll_interval_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
