"""Fill a specified quote-currency notional against the observed depth only."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Fill:
    quantity: float
    vwap: float
    slippage_bps: float
    fee: float
    cash_delta: float


def sweep(levels, side, notional, fee_bps):
    """Levels are asks for a buy or bids for a sell, nearest first. Reject partial fills."""
    if side not in ("buy", "sell") or not isfinite(notional) or notional <= 0:
        raise ValueError("Invalid side or quote notional")
    if not isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("Invalid taker fee")
    direction = 1 if side == "buy" else -1
    remaining, quantity = notional, 0.0
    first = last = None
    for price, available in levels:
        if not (
            isfinite(price) and isfinite(available) and price > 0 and available > 0
        ):
            raise ValueError("Invalid level")
        if last is not None and direction * (price - last) <= 0:
            raise ValueError("Levels must be ordered best first")
        if first is None:
            first = price
        last = price
        used = min(remaining, price * available)
        quantity += used / price
        remaining -= used
        if remaining <= 1e-12 * notional:
            avg = notional / quantity
            fee = notional * fee_bps / 10000
            return Fill(
                quantity,
                avg,
                1e4 * direction * (avg / first - 1),
                fee,
                -direction * notional - fee,
            )
    raise ValueError("Insufficient visible depth")
