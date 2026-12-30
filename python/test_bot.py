"""Comprehensive unit tests for predicted-options-all-week-01 Python options bot."""

from __future__ import annotations

from datetime import date, datetime, timezone
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from market_data import BarSeries, OptionQuote
from main import (
    ApiError,
    BotConfig,
    OptionsBot,
    PersistentState,
    PositionInfo,
    PredictedClient,
    is_close_only_error,
    load_state,
    parse_order_timestamp,
    save_state_atomic,
)
from pricing import (
    bs_greeks,
    bs_price,
    estimate_deribit_side_fee,
    estimate_opra_roundtrip_fee,
    estimate_realized_vol,
    implied_volatility,
    parse_option_symbol,
)
from risk import (
    assert_long_only_order,
    assert_option_order,
    can_cancel_order,
    can_cancel_order_dict,
    check_daily_drawdown_halt,
    compute_entry_qty,
    compute_limit_price,
    evaluate_position_exit,
    format_order_tag,
    format_price_for_tick,
    is_mf1_bind_order,
    is_nyse_regular_session,
)
from strategy import (
    UnderlyingSignal,
    compute_underlying_signal,
    filter_and_score_contract,
    select_best_contracts,
)


class TestPricing(unittest.TestCase):
    def test_put_call_parity(self) -> None:
        s, k, t, sigma, r, q = 500.0, 505.0, 14.0 / 365.0, 0.22, 0.042, 0.013
        c = bs_price(s, k, t, sigma, "call", r=r, q=q)
        p = bs_price(s, k, t, sigma, "put", r=r, q=q)
        lhs = c - p
        rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
        self.assertAlmostEqual(lhs, rhs, places=8)

    def test_iv_recovery_call_and_put(self) -> None:
        for opt in ("call", "put"):
            for target_iv in (0.12, 0.28, 0.65, 1.15):
                s, k, t, r, q = 250.0, 260.0, 21.0 / 365.0, 0.042, 0.005
                px = bs_price(s, k, t, target_iv, opt, r=r, q=q)
                solved = implied_volatility(px, s, k, t, opt, r=r, q=q)
                self.assertIsNotNone(solved)
                self.assertAlmostEqual(solved, target_iv, places=4)  # type: ignore[arg-type]

    def test_iv_rejects_arbitrage_violation(self) -> None:
        self.assertIsNone(implied_volatility(0.01, 500.0, 400.0, 0.1, "call"))
        self.assertIsNone(implied_volatility(600.0, 500.0, 500.0, 0.1, "call"))
        self.assertIsNone(implied_volatility(-1.0, 500.0, 500.0, 0.1, "put"))

    def test_greeks_sanity_and_finite_diff(self) -> None:
        s, k, t, sigma, r, q = 400.0, 400.0, 10.0 / 365.0, 0.25, 0.042, 0.01
        cg = bs_greeks(s, k, t, sigma, "call", r=r, q=q)
        pg = bs_greeks(s, k, t, sigma, "put", r=r, q=q)
        self.assertTrue(0.4 < cg.delta < 0.65)
        self.assertTrue(-0.6 < pg.delta < -0.35)
        self.assertAlmostEqual(cg.delta - pg.delta, math.exp(-q * t), places=6)
        self.assertGreater(cg.gamma, 0.0)
        self.assertAlmostEqual(cg.gamma, pg.gamma, places=8)
        self.assertLess(cg.theta, 0.0)
        self.assertGreater(cg.vega, 0.0)
        # Finite-diff delta check
        eps = 0.01
        fd_delta = (bs_price(s + eps, k, t, sigma, "call", r, q) - bs_price(s - eps, k, t, sigma, "call", r, q)) / (2 * eps)
        self.assertAlmostEqual(cg.delta, fd_delta, places=5)

    def test_parse_occ_and_deribit_symbols(self) -> None:
        occ = parse_option_symbol("SPY270115C00735000")
        self.assertIsNotNone(occ)
        self.assertEqual(occ.venue, "ALPACA_OPRA")  # type: ignore[union-attr]
        self.assertEqual(occ.underlying, "SPY")  # type: ignore[union-attr]
        self.assertEqual(occ.expiry, date(2027, 1, 15))  # type: ignore[union-attr]
        self.assertEqual(occ.option_type, "call")  # type: ignore[union-attr]
        self.assertEqual(occ.strike, 735.0)  # type: ignore[union-attr]
        self.assertEqual(occ.multiplier, 100.0)  # type: ignore[union-attr]
        self.assertEqual(occ.qty_decimals, 0)  # type: ignore[union-attr]

        der = parse_option_symbol("BTC_USDC-29JAN27-50000-C")
        self.assertIsNotNone(der)
        self.assertEqual(der.venue, "DERIBIT")  # type: ignore[union-attr]
        self.assertEqual(der.multiplier, 1.0)  # type: ignore[union-attr]
        self.assertEqual(der.min_qty, 0.01)  # type: ignore[union-attr]

        eth = parse_option_symbol("ETH_USDC-29JAN27-1600-P")
        self.assertIsNotNone(eth)
        self.assertEqual(eth.min_qty, 0.1)  # type: ignore[union-attr]

        self.assertIsNone(parse_option_symbol("SPY"))
        self.assertIsNone(parse_option_symbol("BTC-USD"))
        self.assertIsNone(parse_option_symbol("EURUSD"))

    def test_realized_vol_and_fees(self) -> None:
        closes = [100.0 * math.exp(0.002 * ((-1) ** i)) for i in range(40)]
        rv = estimate_realized_vol(closes)
        self.assertIsNotNone(rv)
        self.assertGreater(rv, 0.05)  # type: ignore[arg-type]
        self.assertGreater(estimate_opra_roundtrip_fee(2, 5.0), 2.0)
        self.assertLessEqual(estimate_deribit_side_fee(0.1, 100000.0, 50.0), 0.1 * 50.0 * 0.125 + 1e-9)


class TestRiskAndGuards(unittest.TestCase):
    def test_out_of_class_refusal(self) -> None:
        for bad_ac, sym in [
            ("stock", "AAPL"),
            ("crypto", "BTC-USD"),
            ("fx", "EURUSD"),
            ("prediction", "YES-EVENT-1"),
            ("option", "SPY"),
        ]:
            with self.assertRaises(ValueError):
                assert_option_order(bad_ac, sym)
        # Valid option passes
        assert_option_order("option", "SPY270115C00735000")
        assert_option_order("option", "BTC_USDC-29JAN27-50000-C")

    def test_mf1_never_cancel_guard(self) -> None:
        self.assertTrue(is_mf1_bind_order("mf1:abcdef234567abcdef234567abcdef234567abcd"))
        self.assertTrue(is_mf1_bind_order("  MF1:xyz234567  "))
        self.assertFalse(can_cancel_order("mf1:abc"))
        self.assertFalse(can_cancel_order(" MF1:abc "))
        # Empty client_order_id and non-option orders are REFUSED.
        self.assertFalse(can_cancel_order(""))
        self.assertFalse(can_cancel_order("   "))
        self.assertFalse(can_cancel_order("mf1.deadbeef.12345", asset_class="crypto", symbol="BTC-USD"))
        self.assertFalse(can_cancel_order("mf1.deadbeef.12345", asset_class="option", symbol="BTC-USD"))
        # Any alias carrying mf1: blocks cancellation.
        self.assertFalse(can_cancel_order_dict({
            "id": "ord_1", "clientOrderId": "mf1:bind123", "asset_class": "option", "symbol": "SPY270115C00735000",
        }))
        self.assertFalse(can_cancel_order_dict({
            "id": "ord_1", "tag": "MF1:bind123", "asset_class": "option", "symbol": "SPY270115C00735000",
        }))
        self.assertFalse(can_cancel_order_dict({
            "id": "mf1:bind123", "client_order_id": "mf1.deadbeef.99", "asset_class": "option", "symbol": "SPY270115C00735000",
        }))
        # Race orders (dot separator, not colon) on option contracts are cancellable when stale.
        self.assertFalse(is_mf1_bind_order("mf1.deadbeef.12345"))
        self.assertTrue(can_cancel_order("mf1.deadbeef.12345", asset_class="option", symbol="SPY270115C00735000"))

        client = PredictedClient("https://example.invalid", "dummy")
        client.request = MagicMock()  # type: ignore[method-assign]
        self.assertFalse(client.cancel_order("ord_1", "mf1:bindnonce", asset_class="crypto", symbol="BTC-USD"))
        self.assertFalse(client.cancel_order("ord_1", "", asset_class="option", symbol="SPY270115C00735000"))
        client.request.assert_not_called()

    def test_order_tag_format(self) -> None:
        self.assertEqual(format_order_tag("A1B2C3D4", 42), "mf1.a1b2c3d4.42")
        with self.assertRaises(ValueError):
            format_order_tag("nothex", 1)
        with self.assertRaises(ValueError):
            format_order_tag("deadbeef", 0)

    def test_long_only_enforcement(self) -> None:
        # Buying to open is allowed.
        assert_long_only_order("buy", 2, 0)
        # Selling to close within held_qty is allowed.
        assert_long_only_order("sell", 2, 2)
        assert_long_only_order("sell", 1, 2)
        # Naked short-to-open is REFUSED.
        with self.assertRaises(ValueError):
            assert_long_only_order("sell", 1, 0)
        # Oversell is REFUSED.
        with self.assertRaises(ValueError):
            assert_long_only_order("sell", 3, 2)

    def test_premium_caps_8pct_24pct_and_integer_qty(self) -> None:
        # Single cap: 8% of 100k = $8,000; limit $5.00 -> $500/contract -> max 16 contracts.
        sized = compute_entry_qty(100000.0, 100000.0, 0.0, 5.00, "SPY270115C00735000", signal_strength=1.0)
        self.assertIsNotNone(sized)
        qty, qty_text = sized  # type: ignore[misc]
        self.assertEqual(qty_text, str(int(qty)))
        self.assertLessEqual(qty * 500.0, 8000.0)
        self.assertGreaterEqual(qty, 1.0)

        # Even if caller passes max_single_frac=0.50, hard ceiling caps at 8%.
        sized_hi = compute_entry_qty(
            100000.0, 100000.0, 0.0, 5.00, "SPY270115C00735000",
            max_single_frac=0.50, signal_strength=1.0,
        )
        self.assertLessEqual(sized_hi[0] * 500.0, 8000.0)  # type: ignore[index]

        # Total cap: 24% of 100k = $24,000; if $23,700 deployed, $300 left -> cannot buy $500 contract.
        self.assertIsNone(compute_entry_qty(100000.0, 80000.0, 23700.0, 5.00, "SPY270115C00735000"))
        # If $24,000 deployed -> blocked.
        self.assertIsNone(compute_entry_qty(100000.0, 80000.0, 24000.0, 1.00, "SPY270115C00735000"))

    def test_market_hours_gating(self) -> None:
        # Wed Dec 30, 2026: 14:30Z = 09:30 ET (open), 14:29Z closed, 20:55Z exit ok / entry cutoff, 21:00Z closed.
        self.assertFalse(is_nyse_regular_session(datetime(2026, 12, 30, 14, 29, tzinfo=timezone.utc)))
        self.assertTrue(is_nyse_regular_session(datetime(2026, 12, 30, 14, 30, tzinfo=timezone.utc), for_entry=True))
        self.assertTrue(is_nyse_regular_session(datetime(2026, 12, 30, 20, 55, tzinfo=timezone.utc), for_entry=False))
        self.assertFalse(is_nyse_regular_session(datetime(2026, 12, 30, 20, 55, tzinfo=timezone.utc), for_entry=True))
        self.assertFalse(is_nyse_regular_session(datetime(2026, 12, 30, 21, 0, tzinfo=timezone.utc)))
        # Friday Jan 1, 2027 (New Year's Day holiday) -> closed.
        self.assertFalse(is_nyse_regular_session(datetime(2027, 1, 1, 16, 0, tzinfo=timezone.utc)))
        # Saturday -> closed.
        self.assertFalse(is_nyse_regular_session(datetime(2027, 1, 2, 16, 0, tzinfo=timezone.utc)))

    def test_limit_pricing_spread_aware(self) -> None:
        # Tight spread joins ask on buy.
        self.assertEqual(compute_limit_price("buy", 5.00, 5.08), 5.08)
        # Wide spread steps inside instead of crossing full ask.
        wide_buy = compute_limit_price("buy", 4.50, 5.50)
        self.assertTrue(5.00 < wide_buy < 5.50)
        # Urgent sell hits bid.
        self.assertEqual(compute_limit_price("sell", 4.50, 5.50, urgent=True), 4.50)
        # Patient TP sell steps inside.
        tp_sell = compute_limit_price("sell", 4.50, 5.50, urgent=False)
        self.assertTrue(4.50 < tp_sell < 5.00)

    def test_exit_rules_tp_sl_trail_dte(self) -> None:
        # Hard stop-loss (-20%)
        dec, peak = evaluate_position_exit(entry_price=5.0, mark_price=3.95, peak_return=0.02, dte=10.0)
        self.assertTrue(dec.should_exit)
        self.assertTrue(dec.urgent)
        self.assertIn("stop_loss", dec.reason)

        # Trailing stop armed after +12%, triggers on 6% giveback
        dec, peak = evaluate_position_exit(entry_price=5.0, mark_price=5.75, peak_return=0.05, dte=10.0)
        self.assertFalse(dec.should_exit)
        self.assertAlmostEqual(peak, 0.15, places=6)
        dec2, peak2 = evaluate_position_exit(entry_price=5.0, mark_price=5.40, peak_return=peak, dte=10.0)
        self.assertTrue(dec2.should_exit)
        self.assertIn("trailing_stop", dec2.reason)
        self.assertAlmostEqual(peak2, 0.15, places=6)

        # Take profit (+25% normal, +18% short DTE, +35% long DTE cheap IV)
        dec_tp, _ = evaluate_position_exit(entry_price=5.0, mark_price=6.30, peak_return=0.20, dte=7.0, iv_rv_ratio=1.0)
        self.assertTrue(dec_tp.should_exit)
        self.assertIn("take_profit", dec_tp.reason)

        dec_tp_short, _ = evaluate_position_exit(entry_price=5.0, mark_price=5.95, peak_return=0.10, dte=3.0, iv_rv_ratio=1.0)
        self.assertTrue(dec_tp_short.should_exit)

        # DTE time-stop (<= 1 day)
        dec_dte, _ = evaluate_position_exit(entry_price=5.0, mark_price=5.10, peak_return=0.02, dte=0.9)
        self.assertTrue(dec_dte.should_exit)
        self.assertIn("dte_stop", dec_dte.reason)

        # DTE time-stop must still fire even when entry_price <= 0.
        dec_dte0, _ = evaluate_position_exit(entry_price=0.0, mark_price=2.50, peak_return=0.0, dte=0.5)
        self.assertTrue(dec_dte0.should_exit)
        self.assertIn("dte_stop", dec_dte0.reason)

    def test_price_increment_tick_rounding_005(self) -> None:
        self.assertEqual(compute_limit_price("buy", 3.10, 3.17, price_increment="0.05"), 3.15)
        self.assertEqual(format_price_for_tick(3.17, "0.05"), "3.15")
        self.assertEqual(compute_limit_price("sell", 3.12, 3.20, urgent=True, price_increment="0.05"), 3.10)
        self.assertEqual(compute_limit_price("buy", 3.00, 3.50, price_increment="0.05"), 3.35)

    def test_daily_drawdown_halt(self) -> None:
        self.assertFalse(check_daily_drawdown_halt(99000.0, 100000.0))
        self.assertTrue(check_daily_drawdown_halt(98400.0, 100000.0))


class TestStrategyAndState(unittest.TestCase):
    def test_spread_and_iv_rv_filters(self) -> None:
        now = datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc)
        sig = UnderlyingSignal(
            underlying="SPY", spot=736.0, direction="call", score=0.65, rv=0.18,
            ema_fast=735.0, ema_mid=733.0, ema_slow=730.0, rsi=58.0, breakout=False, reason="bull",
        )
        t = 9.0 / 365.0
        fair_px = bs_price(736.0, 737.0, t, 0.19, "call", r=0.042, q=0.013)
        good_q = OptionQuote(
            symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
            expiry=date(2027, 1, 8), option_type="call", strike=737.0,
            bid=round(fair_px - 0.10, 2), ask=round(fair_px + 0.10, 2), volume=500, open_interest=2000,
        )
        res = filter_and_score_contract(good_q, sig, as_of=now)
        self.assertIsNotNone(res)

        # Wide spread (>12% and >$0.10) refused.
        wide_q = OptionQuote(
            symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
            expiry=date(2027, 1, 8), option_type="call", strike=737.0,
            bid=round(fair_px * 0.85, 2), ask=round(fair_px * 1.15, 2), volume=500, open_interest=2000,
        )
        self.assertIsNone(filter_and_score_contract(wide_q, sig, as_of=now, max_spread_pct=0.12))

        # Wide spread percentage (<= $0.10 absolute, e.g. $0.40/$0.50 = 22.2%) must be strictly rejected.
        tiny_wide_q = OptionQuote(
            symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
            expiry=date(2027, 1, 8), option_type="call", strike=737.0,
            bid=0.40, ask=0.50, volume=500, open_interest=2000,
        )
        self.assertIsNone(filter_and_score_contract(tiny_wide_q, sig, as_of=now, max_spread_pct=0.09))

        # Grossly overpriced IV (IV/RV >> 1.65) refused.
        rich_px = bs_price(736.0, 737.0, t, 0.40, "call", r=0.042, q=0.013)
        rich_q = OptionQuote(
            symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
            expiry=date(2027, 1, 8), option_type="call", strike=737.0,
            bid=round(rich_px - 0.05, 2), ask=round(rich_px + 0.05, 2), volume=500, open_interest=2000,
        )
        self.assertIsNone(filter_and_score_contract(rich_q, sig, as_of=now))

        # Low bid (<0.25) refused.
        cheap_q = OptionQuote(
            symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
            expiry=date(2027, 1, 8), option_type="call", strike=737.0,
            bid=0.20, ask=0.24, volume=500, open_interest=2000,
        )
        self.assertIsNone(filter_and_score_contract(cheap_q, sig, as_of=now))

        # close_only symbol refused.
        self.assertIsNone(filter_and_score_contract(good_q, sig, as_of=now, close_only_symbols={"SPY270108C00737000"}))

    def test_bullish_and_bearish_signals(self) -> None:
        up_closes = [100.0 + i * 0.25 for i in range(60)]
        up_bars = BarSeries("SPY", up_closes[-1], list(range(60)), up_closes, [c + 0.1 for c in up_closes], [c - 0.1 for c in up_closes], [1000.0] * 60)
        sig_up = compute_underlying_signal(up_bars)
        self.assertEqual(sig_up.direction, "call")

        dn_closes = [120.0 - i * 0.25 for i in range(60)]
        dn_bars = BarSeries("SPY", dn_closes[-1], list(range(60)), dn_closes, [c + 0.1 for c in dn_closes], [c - 0.1 for c in dn_closes], [1000.0] * 60)
        sig_dn = compute_underlying_signal(dn_bars)
        self.assertEqual(sig_dn.direction, "put")

    def test_state_reload_and_atomic_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / ".bot_state.json"
            st = PersistentState(
                seq=9999999999,
                peak_returns={"SPY270115C00735000": 0.18},
                pending_exits={"SPY270115C00735000": {"reason": "stop_loss", "ts": 123.0}},
                close_only_symbols={"NVDA270115C00140000"},
                close_failed_symbols={"QQQ270115P00600000"},
                day_start_date="2026-12-30",
                day_start_equity=100000.0,
            )
            save_state_atomic(p, st)
            loaded = load_state(p)
            self.assertEqual(loaded.seq, 9999999999)
            self.assertAlmostEqual(loaded.peak_returns["SPY270115C00735000"], 0.18)
            self.assertIn("SPY270115C00735000", loaded.pending_exits)
            self.assertIn("NVDA270115C00140000", loaded.close_only_symbols)
            self.assertIn("QQQ270115P00600000", loaded.close_failed_symbols)
            self.assertEqual(loaded.day_start_equity, 100000.0)

    def test_close_failed_blocks_new_entries_and_422_close_only_persists(self) -> None:
        err = ApiError(422, "/v1/orders", '{"error":"symbol is close_only"}')
        self.assertTrue(is_close_only_error(err))

        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / ".bot_state.json"
            cfg = BotConfig(
                commit8="abcd1234",
                underlyings=["SPY"],
                state_file=state_path,
                dry_run=False,
                once=True,
            )
            st = PersistentState(seq=1700000000, close_failed_symbols={"QQQ270115P00600000"})
            mock_client = MagicMock(spec=PredictedClient)
            mock_client.get_account.return_value = {"equity": "100000", "cash": "95000"}
            # QQQ still held -> close_failed stays active and MUST block new opens.
            mock_client.get_positions.return_value = [
                PositionInfo(symbol="QQQ270115P00600000", qty=1.0, qty_text="1", avg_entry_price=5.0, mark_price=4.9),
            ]
            mock_client.get_open_orders.return_value = ([], True)
            mock_client.list_active_options.return_value = ({}, True)

            bot = OptionsBot(cfg, st, client=mock_client)
            up_closes = [700.0 + i * 0.5 for i in range(60)]
            fake_bars = BarSeries("SPY", up_closes[-1], list(range(60)), up_closes, [c + 0.1 for c in up_closes], [c - 0.1 for c in up_closes], [1000.0] * 60)
            with patch("main.fetch_yahoo_bars", return_value=fake_bars), patch("main.fetch_nasdaq_option_chain", return_value=[]):
                res = bot.run_cycle(now=datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc))
            self.assertEqual(res["status"], "blocked_close_failed")
            mock_client.place_option_order.assert_not_called()

    def test_pending_exit_latches_until_flat_and_persists_422_close_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / ".bot_state.json"
            cfg = BotConfig(commit8="abcd1234", underlyings=["SPY"], state_file=state_path, dry_run=False, once=True)
            st = PersistentState(seq=1700000000)
            mock_client = MagicMock(spec=PredictedClient)
            mock_client.get_account.return_value = {"equity": "100000", "cash": "95000"}
            mock_client.get_positions.return_value = [
                PositionInfo(symbol="SPY270108C00737000", qty=2.0, qty_text="2.00", avg_entry_price=5.0, mark_price=3.5),
            ]
            mock_client.get_open_orders.return_value = ([], True)
            mock_client.list_active_options.return_value = ({}, True)
            mock_client.place_option_order.side_effect = ApiError(422, "/v1/orders", '{"detail":"close_only"}')

            bot = OptionsBot(cfg, st, client=mock_client)
            with patch("main.fetch_yahoo_bars", return_value=None), patch("main.fetch_nasdaq_option_chain", return_value=[]):
                bot.run_cycle(now=datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc))

            # Verify OPRA sell qty_text formatted cleanly as integer "2" (not "2.00").
            call_kwargs = mock_client.place_option_order.call_args.kwargs
            self.assertEqual(call_kwargs["qty_text"], "2")

            reloaded = load_state(state_path)
            self.assertIn("SPY270108C00737000", reloaded.pending_exits)
            self.assertIn("SPY270108C00737000", reloaded.close_only_symbols)
            self.assertIn("SPY270108C00737000", reloaded.close_failed_symbols)

    def test_get_positions_reads_avg_cost(self) -> None:
        client = PredictedClient("https://example.invalid", "dummy")
        client.request = MagicMock(return_value={  # type: ignore[method-assign]
            "items": [
                {
                    "symbol": "SPY270108C00737000",
                    "asset_class": "option",
                    "qty": "3",
                    "avg_cost": "4.25",
                    "avg_entry_price": "9.99",
                    "mark_price": "4.50",
                }
            ]
        })
        positions = client.get_positions()
        self.assertEqual(len(positions), 1)
        self.assertAlmostEqual(positions[0].avg_entry_price, 4.25)

    def test_open_orders_fetch_error_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / ".bot_state.json"
            cfg = BotConfig(commit8="abcd1234", underlyings=["SPY"], state_file=state_path, dry_run=False, once=True)
            st = PersistentState(seq=1700000000)
            mock_client = MagicMock(spec=PredictedClient)
            mock_client.get_account.return_value = {"equity": "100000", "cash": "100000"}
            mock_client.get_positions.return_value = [
                PositionInfo(symbol="SPY270108C00737000", qty=1.0, qty_text="1", avg_entry_price=5.0, mark_price=2.0),
            ]
            mock_client.get_open_orders.return_value = ([], False)
            mock_client.list_active_options.return_value = ({}, True)

            bot = OptionsBot(cfg, st, client=mock_client)
            res = bot.run_cycle(now=datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc))
            self.assertEqual(res["status"], "open_orders_fetch_failed")
            mock_client.place_option_order.assert_not_called()

    def test_accepted_at_timestamp_and_cancel_requested_skip(self) -> None:
        dt_rfc = parse_order_timestamp("2026-12-30T15:00:00Z")
        self.assertIsNotNone(dt_rfc)
        dt_ms = parse_order_timestamp(int(dt_rfc.timestamp() * 1000))  # type: ignore[union-attr]
        dt_ns = parse_order_timestamp(int(dt_rfc.timestamp() * 1_000_000_000))  # type: ignore[union-attr]
        self.assertAlmostEqual(dt_ms.timestamp(), dt_rfc.timestamp(), places=2)  # type: ignore[union-attr]
        self.assertAlmostEqual(dt_ns.timestamp(), dt_rfc.timestamp(), places=2)  # type: ignore[union-attr]

        cfg = BotConfig(commit8="abcd1234", dry_run=False)
        st = PersistentState(seq=1700000000)
        mock_client = MagicMock(spec=PredictedClient)
        mock_client.cancel_order.return_value = True
        bot = OptionsBot(cfg, st, client=mock_client)
        now = datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc)
        orders = [
            # Stale normal option order -> MUST cancel
            {"id": "o1", "client_order_id": "mf1.abcd1234.1", "asset_class": "option", "symbol": "SPY270108C00737000", "status": "open", "accepted_at": "2026-12-30T15:50:00Z"},
            # Already cancel_requested -> MUST skip
            {"id": "o2", "client_order_id": "mf1.abcd1234.2", "asset_class": "option", "symbol": "SPY270108C00737000", "status": "open", "cancel_requested": True, "accepted_at": "2026-12-30T15:50:00Z"},
            # Pending cancel status -> MUST skip
            {"id": "o3", "client_order_id": "mf1.abcd1234.3", "asset_class": "option", "symbol": "SPY270108C00737000", "status": "pending_cancel", "accepted_at": "2026-12-30T15:50:00Z"},
            # Permanent BTC-USD mf1: bind order -> NEVER cancel
            {"id": "o4", "client_order_id": "mf1:bindnonce123456", "asset_class": "crypto", "symbol": "BTC-USD", "status": "open", "accepted_at": "2026-12-27T18:40:00Z"},
        ]
        canceled = bot._cancel_stale_open_orders(orders, now=now)
        self.assertEqual(canceled, {"o1"})
        mock_client.cancel_order.assert_called_once()

    def test_mf1_bind_order_excluded_from_slots_and_buy_seq_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / ".bot_state.json"
            cfg = BotConfig(commit8="abcd1234", underlyings=["SPY"], state_file=state_path, max_positions=2, dry_run=False, once=True)
            st = PersistentState(seq=1700000000)
            mock_client = MagicMock(spec=PredictedClient)
            mock_client.get_account.return_value = {"equity": "100000", "cash": "95000"}
            # 1 held QQQ position + its open SELL exit (should count as ONLY 1 slot, not 2!)
            # + 1 permanent BTC-USD mf1: bind order (MUST count as 0 slots!)
            mock_client.get_positions.return_value = [
                PositionInfo(symbol="QQQ270108C00675000", qty=1.0, qty_text="1", avg_entry_price=5.0, mark_price=5.1),
            ]
            mock_client.get_open_orders.return_value = ([
                {"id": "bind1", "client_order_id": "mf1:bindnonce123456", "asset_class": "crypto", "symbol": "BTC-USD", "side": "buy", "status": "open", "qty": "0.0001", "limit_price": "1"},
                {"id": "sell1", "client_order_id": "mf1.abcd1234.10", "asset_class": "option", "symbol": "QQQ270108C00675000", "side": "sell", "status": "open", "qty": "1", "limit_price": "5.5", "accepted_at": "2026-12-30T15:59:00Z"},
            ], True)
            mock_client.list_active_options.return_value = ({
                "SPY270108C00737000": {"symbol": "SPY270108C00737000", "asset_class": "option", "status": "active", "close_only": False, "price_increment": "0.05"},
            }, True)

            seen_seq_before_post: list[int] = []

            def fake_place(**kwargs: object) -> dict[str, object]:
                reloaded = load_state(state_path)
                seen_seq_before_post.append(reloaded.seq)
                self.assertEqual(kwargs["price_increment"], "0.05")
                return {"receipt": {"order_id": "new1"}, "order": {"status": "accepted"}}

            mock_client.place_option_order.side_effect = fake_place
            now = datetime(2026, 12, 30, 16, 0, tzinfo=timezone.utc)
            up_closes = [730.0 + i * 0.12 + (0.6 if i % 2 == 0 else -0.6) for i in range(60)]
            fake_bars = BarSeries("SPY", up_closes[-1], list(range(60)), up_closes, [c + 0.15 for c in up_closes], [c - 0.15 for c in up_closes], [1000.0] * 60)
            t = 9.0 / 365.0
            fair = bs_price(up_closes[-1], 737.0, t, 0.10, "call", r=0.042, q=0.013)
            spy_q = OptionQuote(
                symbol="SPY270108C00737000", venue="ALPACA_OPRA", underlying="SPY",
                expiry=date(2027, 1, 8), option_type="call", strike=737.0,
                bid=round(fair - 0.04, 2), ask=round(fair + 0.04, 2), volume=500, open_interest=2000,
            )
            bot = OptionsBot(cfg, st, client=mock_client)
            with patch("main.fetch_yahoo_bars", return_value=fake_bars), patch("main.fetch_nasdaq_option_chain", return_value=[spy_q]):
                res = bot.run_cycle(now=now)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(len(res["orders"]), 1)
            self.assertEqual(len(seen_seq_before_post), 1)
            self.assertGreater(seen_seq_before_post[0], 1700000000)

    def test_list_active_options_not_cached_on_error_or_empty(self) -> None:
        cfg = BotConfig(commit8="abcd1234", dry_run=False)
        st = PersistentState(seq=1700000000)
        mock_client = MagicMock(spec=PredictedClient)
        mock_client.list_active_options.side_effect = [({}, False), ({}, True)]
        bot = OptionsBot(cfg, st, client=mock_client)
        bot._get_tradable_map("SPY")
        self.assertNotIn("SPY", bot._instrument_cache)
        bot._get_tradable_map("SPY")
        self.assertNotIn("SPY", bot._instrument_cache)
        self.assertEqual(mock_client.list_active_options.call_count, 2)


if __name__ == "__main__":
    unittest.main()
