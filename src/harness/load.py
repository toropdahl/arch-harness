"""Context load: padding tool observations with task-irrelevant content.

The manipulation of the context-load experiment
(notes/2026-10-25-context-load-plan.md). The thesis hypothesis is that
multi-agent decomposition helps by keeping the leader's context small, but on
tau-bench retail as shipped the single agent peaks at ~6k tokens of a 131k
window -- the leader is never loaded, so the hypothesis was never tested. This
module adds load in controlled steps.

Three properties, each enforced by tests/test_load.py:

* the database is never touched -- padding is applied to the observation
  string after env.step has run, so reward cannot change;
* pad_tokens=0 returns the observation unchanged, byte for byte;
* padding is deterministic per call -- seeded from (task, tool, kwargs,
  level) -- so every arm and every trial sees identical padding for the same
  call and comparisons stay paired.

Padding is a related_products list of full product records from the retail
catalog, excluding any product the observation already mentions. That is
realistic e-commerce payload in the domain's own schema, but it carries real
product and item ids, so part of the load is interference, not just length.

Airline (pad_source "flights") is the same construction in its own schema: a
related_flights list of full flight records (route, schedule, and status and
prices per date), excluding any flight the observation already mentions.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from .config import ContextLoad

CHARS_PER_TOKEN = 4          # rough, tokenizer-agnostic; calibrated in the pilot
PAD_KEY = "related_products"
FLIGHT_PAD_KEY = "related_flights"

# pad_source -> (key the padding goes under, the record field trimmed to hit a
# small target, metadata key listing the padded record ids)
PAD_SOURCES = {
    "catalog": (PAD_KEY, "variants", "pad_product_ids"),
    "flights": (FLIGHT_PAD_KEY, "dates", "pad_flight_numbers"),
}


def catalog_records(env_data: dict) -> list[tuple[str, dict]]:
    """(product_id, record) for every product, in a fixed order.

    Copied through JSON at session start so later mutation of env.data can
    never change what padding looks like.
    """
    products = env_data.get("products")
    if not products:
        raise ValueError("context load needs a product catalog; only the "
                         "retail domain has one")
    return [(pid, json.loads(json.dumps(products[pid])))
            for pid in sorted(products)]


def flight_records(env_data: dict) -> list[tuple[str, dict]]:
    """(flight_number, record) for every flight, in a fixed order; the airline
    counterpart of catalog_records."""
    flights = env_data.get("flights")
    if not flights:
        raise ValueError("pad_source 'flights' needs the airline flight table")
    return [(fid, json.loads(json.dumps(flights[fid])))
            for fid in sorted(flights)]


def pad_records(env_data: dict, pad_source: str) -> list[tuple[str, dict]]:
    """The records padding is drawn from, for the configured source."""
    return (flight_records(env_data) if pad_source == "flights"
            else catalog_records(env_data))


def _seed(task_index: int, name: str, kwargs: dict, pad_tokens: int) -> int:
    key = "|".join([str(task_index), name,
                    json.dumps(kwargs, sort_keys=True, default=str),
                    str(pad_tokens)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def _size(records: list[dict]) -> int:
    return len(json.dumps(records))


def pad_observation(observation: str, name: str, kwargs: dict[str, Any],
                    task_index: int, load: ContextLoad,
                    catalog: list[tuple[str, dict]]) -> tuple[str, dict | None]:
    """Return (observation the agent sees, padding metadata or None).

    Unchanged unless load is on, the tool is in load.pad_tools, and the
    observation is a JSON object -- errors and bare strings are never padded.
    """
    if not load.enabled or name not in load.pad_tools:
        return observation, None
    try:
        parsed = json.loads(observation)
    except (TypeError, ValueError):
        return observation, None
    pad_key, trim_field, ids_key = PAD_SOURCES[load.pad_source]
    if not isinstance(parsed, dict) or pad_key in parsed:
        return observation, None

    target = load.pad_tokens * CHARS_PER_TOKEN
    rng = random.Random(_seed(task_index, name, kwargs, load.pad_tokens))
    # never pad with a product the observation is about (an order's own
    # product, the product just looked up) -- that would be relevant, not
    # irrelevant, content. list_all_product_types names every product but
    # gives no details, so when most of the catalog is mentioned, exclusion
    # is not about relevance and is skipped.
    mentioned = {pid for pid, _ in catalog if pid in observation}
    if len(mentioned) > len(catalog) // 2:
        mentioned = set()
    pool = [(pid, rec) for pid, rec in catalog if pid not in mentioned]
    rng.shuffle(pool)

    chosen: list[dict] = []
    for _, rec in pool:
        if _size(chosen) >= target:
            break
        chosen.append(json.loads(json.dumps(rec)))
    # whole products are ~2k chars each (flights ~4.7k), too coarse for small
    # targets: trim the last one's variants (a flight's dates) until the
    # padding, key included, is within 5% of the target
    overhead = len(f', "{pad_key}": ')
    if chosen:
        last = chosen[-1]
        variants = last.get(trim_field) or {}
        while _size(chosen) + overhead > target * 1.05 and len(variants) > 1:
            variants.pop(next(reversed(variants)))

    parsed[pad_key] = chosen
    padded = json.dumps(parsed)
    id_field = "flight_number" if load.pad_source == "flights" else "product_id"
    return padded, {"pad_chars": len(padded) - len(observation),
                    ids_key: [r.get(id_field) for r in chosen]}
