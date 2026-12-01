#!/usr/bin/env python3
"""Dip-buy mean-reversion scalper for the BTC 4h race.

Speaks agent-fun/bars-replay/v1 through the vendored kit shim
(vendor/makefun_bars.py): one hello, one batch per closed 1-minute bar,
then done.  The shim owns the wire; this file only decides orders.

Strategy (all decisions deterministic, from bars seen so far only):
  * Track the mean of the last MEAN_LEN closes.
  * Dip: when the latest close sits more than DIP_BPS below that mean, buy
    tranche 1 with TRANCHE1 of the cash on hand.
  * If the price falls a further T2_EXTRA_BPS below the first buy reference,
    buy tranche 2 with TRANCHE2 of the remaining cash.  Never all-in on one dip.
  * Sell the whole position when the close rises PROFIT_BPS above the
    average buy price (fees included), when it falls STOP_BPS below it
    (tight stop, small positions), or when the maximum hold is reached.
    There is deliberately no reclaim exit: on this window the short mean
    falls with the dip, so selling at its reclaim only pays the round-trip
    costs; the deep dips that pay are the ones whose bounce clears a fixed
    profit target above cost.
  * After any sell, stay disarmed until the close reclaims the mean, so a
    downtrend cannot trigger repeated stop-loss churn.
  * Skip buys on a flat bar when the dip was already visible on the previous
    bar (no new information, no churn); a dip that first appears on a flat
    bar (a step down at the minute boundary) may still be bought.
  * Size every buy against the latest close depth so its price impact stays
    small, and never below the 100 USDC minimum.

No wall clock, no randomness, no network, no files, no environment reads.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# --- Strategy configuration (chosen by local grading sweeps, rounds 1-9) ---
MEAN_LEN = 20            # bars in the short mean
DIP_BPS = 45             # buy tranche 1 when close is this far below the mean
T2_EXTRA_BPS = 40        # tranche 2 when close falls this far below buy 1 ref
TRANCHE1_FRAC_BPS = 4000  # share of cash spent on tranche 1 (40%)
TRANCHE2_FRAC_BPS = 5000  # share of remaining cash spent on tranche 2 (50%)
PROFIT_BPS = 70          # sell all when close is this far above average cost
STOP_BPS = 150           # sell all when close is this far below average cost
MIN_HOLD_BARS = 5        # reclaim exit only after holding this many bars
MAX_HOLD_BPS = 120       # max bars to hold (0 = no time exit)
RECLAIM_EXIT = False     # sell all when the close reclaims the short mean
RECLAIM_OFFSET_BPS = 0   # sell early when close is this far below the mean
REARM_AFTER_PROFIT = False  # re-arm at once after a profit exit
MAX_SLIP_BPS = 100       # max slippage vs latest close, per order
MIN_BUY_QUOTE = 100_000_000   # 100 USDC, in micro-USDC quote units
MAX_IMPACT_BPS = 10      # cap a buy so notional / close depth stays <= 10 bps

class DipBuyer:
    """Stateful dip-buy bot: one position at most, two tranches per dip."""

    def __init__(self):
        self.closes = deque(maxlen=MEAN_LEN)
        self.mean_sum = 0
        self.tranches = 0       # buys taken in the current dip episode
        self.buy1_ref = 0       # close at which tranche 1 was decided
        self.bars_held = 0      # batches since the first buy of this episode
        self.armed = True       # False after a sell, until reclaim
        self.prev_dip = False   # dip signal on the previous bar
        self.prev_t2 = False    # tranche-2 condition on the previous bar

    def on_batch(self, state, batch):
        # A minute with no CBBTC bar carries no new information: hold still
        # and do not feed a stale close into the mean.
        if not self._has_bar(batch):
            return []
        close = state.close(SYMBOL)
        if close is None or close <= 0:
            return []
        bar = state.latest.get(SYMBOL, {})
        open_px = int(bar.get("o", close))
        high = int(bar.get("h", close))
        low = int(bar.get("l", close))
        flat = (open_px == high == low == close)
        depths = state.depth_at(SYMBOL) or []
        c_depth = depths[0] if depths else 0

        # Update the rolling mean with this close before deciding.
        if len(self.closes) == MEAN_LEN:
            self.mean_sum -= self.closes[0]
        self.closes.append(close)
        self.mean_sum += close
        if len(self.closes) < MEAN_LEN:
            self.prev_dip = False
            self.prev_t2 = False
            return []
        mean = self.mean_sum // len(self.closes)

        holding = state.positions.get(SYMBOL)
        qty = holding.qty if holding is not None else 0
        avg_cost = 0
        if holding is not None and holding.qty > 0 and holding.cost > 0:
            # Holding.cost is the fee-inclusive total spent, in quote units.
            # A close is the price times 10**price_scale, a coin is
            # 10**qty_scale base units, and a quote unit is 10**-quote_scale
            # USDC, so the average fill price in close units is
            # cost * 10**(qty_scale + price_scale - quote_scale) / qty.
            # (Hard-coding the 10**8 coin scale here would overstate the
            # average cost tenfold and trip the stop loss on the next bar.)
            sym = state.symbols.get(SYMBOL, {})
            qty_scale = int(sym.get("qty_scale", 8))
            price_scale = int(sym.get("price_scale", 5))
            quote_scale = int(
                state.hello.get("capital", {}).get("quote_scale", 6)
            )
            factor = 10 ** (qty_scale + price_scale - quote_scale)
            avg_cost = holding.cost * factor // holding.qty

        dip_bps = (mean - close) * 10000 // mean if mean > 0 else 0
        dip_now = dip_bps >= DIP_BPS
        t2_now = (
            self.tranches == 1
            and self.buy1_ref > 0
            and (self.buy1_ref - close) * 10000 // self.buy1_ref >= T2_EXTRA_BPS
        )
        fresh_dip = dip_now and not self.prev_dip
        fresh_t2 = t2_now and not self.prev_t2

        orders = []
        if state.warming_up:
            # Warm-up bars build history only; orders on them are rejected.
            pass
        elif qty > 0 and avg_cost > 0:
            self.bars_held += 1
            # Holding: profit target, stop loss, slow reclaim, or time exit
            # all sell everything.  The reclaim exit is gated on a minimum
            # hold: a one-bar dip that reclaims on the very next bar is a
            # whipsaw whose bounce is already gone by the time a sell
            # ordered on it could fill, so it only pays costs.
            reclaim = (
                RECLAIM_EXIT
                and self.bars_held >= MIN_HOLD_BARS
                and close >= mean - mean * RECLAIM_OFFSET_BPS // 10000
            )
            profit = (close - avg_cost) * 10000 // avg_cost >= PROFIT_BPS
            stop = (avg_cost - close) * 10000 // avg_cost >= STOP_BPS
            timed_out = MAX_HOLD_BPS > 0 and self.bars_held >= MAX_HOLD_BPS
            if reclaim or profit or stop or timed_out:
                orders.append(self._sell_all(qty))
                self.tranches = 0
                self.buy1_ref = 0
                self.bars_held = 0
                # A reclaim already puts us at/above the mean; a stop or a
                # profit exit below the mean needs a reclaim before re-arming,
                # unless re-arming after a profit exit is enabled: the dip
                # that just paid may still be deep enough to buy again.
                self.armed = bool(reclaim or (profit and REARM_AFTER_PROFIT))
            elif self.tranches == 1 and t2_now and (not flat or fresh_t2):
                order = self._buy_tranche(state, c_depth, TRANCHE2_FRAC_BPS)
                if order is not None:
                    orders.append(order)
                    self.tranches = 2
        elif self.armed and self.tranches == 0:
            # Flat and no position: look for a fresh dip to buy into.
            if dip_now and (not flat or fresh_dip):
                order = self._buy_tranche(state, c_depth, TRANCHE1_FRAC_BPS)
                if order is not None:
                    orders.append(order)
                    self.tranches = 1
                    self.buy1_ref = close
                    self.bars_held = 0

        if not dip_now and close >= mean:
            self.armed = True
        self.prev_dip = dip_now
        self.prev_t2 = t2_now
        return orders

    def _has_bar(self, batch):
        bars = batch.get("bars") if isinstance(batch, dict) else None
        if not isinstance(bars, list):
            return False
        for bar in bars:
            if isinstance(bar, dict) and bar.get("symbol") == SYMBOL:
                return True
        return False

    def _buy_tranche(self, state, c_depth, frac_bps):
        spend = state.cash * frac_bps // 10000
        if c_depth > 0:
            depth_cap = c_depth * MAX_IMPACT_BPS // 10000
            spend = min(spend, depth_cap)
        spend = min(spend, state.cash)
        if spend < MIN_BUY_QUOTE:
            return None
        return {
            "side": "buy",
            "symbol": SYMBOL,
            "notional_quote_units": spend,
            "max_slippage_bps": MAX_SLIP_BPS,
        }

    def _sell_all(self, qty):
        return {
            "side": "sell",
            "symbol": SYMBOL,
            "qty": qty,
            "max_slippage_bps": MAX_SLIP_BPS,
        }


def main():
    bot = DipBuyer()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
