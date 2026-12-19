"""Only timestamped per-rank listings qualify for monetary calculations."""
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

CATALOG = json.loads(Path(__file__).with_name("players.json").read_text(encoding="utf8"))


def configured():
    return os.getenv("OL2_MARKET_URL", "").startswith("https://")


def is_fresh(value, now=None):
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return 0 <= ((now or datetime.now(timezone.utc)) - stamp).total_seconds() <= 60
    except (TypeError, ValueError, AttributeError):
        return False


def checked_prices(item, now):
    if not is_fresh(item.get("as_of"), now) or item.get("estimated", False):
        return {}
    prices = item.get("lowest_wan")
    if not isinstance(prices, dict):
        return {}
    if not all(type(prices.get(str(i))) in (int, float) and
               math.isfinite(prices[str(i)]) and prices[str(i)] > 0 for i in range(1, 8)):
        return {}
    return {str(i): prices[str(i)] for i in range(1, 8)}


async def quotes(ids):
    url = os.getenv("OL2_MARKET_URL", "")
    if not url.startswith("https://") or not ids:
        return {}
    try:
        async with httpx.AsyncClient(timeout=4) as client:
            response = await client.get(url, params={"ids": ",".join(ids)})
            response.raise_for_status()
            data = response.json()
        now = datetime.now(timezone.utc)
        return {key: {"prices": prices, "as_of": data[key]["as_of"]}
                for key in ids if key in data and (prices := checked_prices(data[key], now))}
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        import logging
        logging.getLogger(__name__).warning("Market feed unavailable or malformed")
        return {}


PRESETS = {"historic_humphries": "4788", "historic_debusscher_73": "4160",
           "historic_afflalo_12": "4779", "historic_wilkes_80": "4808",
           "current_jarrett_allen": "1153", "hall_curry_14": "4820"}


def player_id(cid):
    return PRESETS.get(cid, (cid or "").removeprefix("ol2_"))


async def price_inputs(cid):
    key = player_id(cid)
    quote = (await quotes([key])).get(key) if key in CATALOG else None
    return quote, {i: quote["prices"][str(i)] if quote else 0.0 for i in range(1, 8)}


def card_metrics(data):
    if isinstance(data, list):
        return [card_metrics(v) for v in data]
    if isinstance(data, dict):
        return {k: card_metrics(v) for k, v in data.items()
                if "wan" not in k and k not in {"beat_market_buy_rate", "is_contract_positive_ev",
                    "is_arbitrage_after_tax", "fractional_kelly_ratio", "break_even_prob", "risk_curve"}}
    return data
