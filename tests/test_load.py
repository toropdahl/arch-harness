"""Tests for the context-load manipulation (src/harness/load.py).

The experiment is only valid if padding changes what the agent SEES and
nothing else. Each test below guards one property the analysis relies on:

1  L0 is a byte-for-byte no-op through TauSession.call_tool, so runs made
   before this code existed can serve as the L0 cells
2  padding is deterministic per call (identical across arms and trials) and
   differs between calls
3  padding never reaches the database: replaying gold actions at L2 leaves
   exactly the same data hash as at L0, and the full harness path (mock model
   -> framework -> tool shims -> env.step -> user sim) still scores 1.0
4  padding size lands within 10% of the target
5  errors, bare strings, write tools and non-listed tools are never padded,
   and products already in the observation are never used as padding
6  the YAML context_load block parses, and bad values fail loudly

No API keys or network: the user simulator is never called (reset is
stubbed) except in test 3b, which uses the local mock server.

Run:  python tests/test_load.py      (or pytest tests/test_load.py)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tau_bench.envs import get_env
from tau_bench.types import RESPOND_ACTION_NAME

from harness.config import ContextLoad, load_config
from harness.load import CHARS_PER_TOKEN, PAD_KEY, catalog_records, pad_observation
from harness.tau_adapter import TauSession

L1 = ContextLoad(pad_tokens=2000)
L2 = ContextLoad(pad_tokens=8000)
# tasks whose gold solutions exercise every padded tool and several writes
TASKS = [0, 1, 3, 16, 46]


def make_session(task_index: int, load: ContextLoad | None) -> TauSession:
    """A real TauSession on a real env, fully offline.

    user_strategy must be "human": tau-bench's LLM user simulator calls its
    model inside Env.__init__ (load_user -> reset -> generate_next_message),
    so "llm" would hit the OpenAI API on every construction. The human
    simulator's reset reads stdin, so reset is stubbed. env.data is loaded at
    env init either way."""
    env = get_env("retail", user_strategy="human", user_model="gpt-4o",
                  user_provider="openai", task_split="test",
                  task_index=task_index)
    env.reset = lambda task_index=None: SimpleNamespace(observation="(stub)")
    return TauSession(env, task_index, max_turns=30, context_load=load)


def gold_actions(session: TauSession) -> list:
    return [a for a in session.env.tasks[session.task_index].actions
            if a.name != RESPOND_ACTION_NAME]


def replay(task_index: int, load: ContextLoad | None) -> tuple[list[str], str, TauSession]:
    s = make_session(task_index, load)
    obs = [s.call_tool(a.name, dict(a.kwargs)) for a in gold_actions(s)]
    return obs, s.env.get_data_hash(), s


# 1 -------------------------------------------------------------------------

def test_l0_is_byte_identical():
    """call_tool at pad_tokens=0 returns exactly what env.step returns."""
    for t in TASKS:
        bare = make_session(t, None)
        raw = [bare.env.step(a).observation for a in gold_actions(bare)]
        obs_l0, hash_l0, s = replay(t, ContextLoad(pad_tokens=0))
        assert obs_l0 == raw, f"task {t}: L0 changed an observation"
        assert hash_l0 == bare.env.get_data_hash()
        assert all("pad_chars" not in e for e in s.trajectory)


# 2 -------------------------------------------------------------------------

def test_deterministic_across_sessions():
    for t in TASKS:
        a, _, _ = replay(t, L2)
        b, _, _ = replay(t, L2)
        assert a == b, f"task {t}: padding not deterministic"


def test_differs_between_calls_and_levels():
    s = make_session(0, L2)
    cat = s._catalog
    obs = s.env.step(gold_actions(s)[1]).observation    # get_order_details
    p1, m1 = pad_observation(obs, "get_order_details", {"order_id": "#W2378156"}, 0, L2, cat)
    p2, m2 = pad_observation(obs, "get_order_details", {"order_id": "#W0000000"}, 0, L2, cat)
    p3, m3 = pad_observation(obs, "get_order_details", {"order_id": "#W2378156"}, 1, L2, cat)
    p4, m4 = pad_observation(obs, "get_order_details", {"order_id": "#W2378156"}, 0, L1, cat)
    assert m1["pad_product_ids"] != m2["pad_product_ids"], "kwargs ignored by seed"
    assert m1["pad_product_ids"] != m3["pad_product_ids"], "task ignored by seed"
    assert m4["pad_chars"] < m1["pad_chars"]


# 3 -------------------------------------------------------------------------

def test_padding_never_reaches_database():
    for t in TASKS:
        _, hash_l0, _ = replay(t, None)
        obs_l2, hash_l2, s = replay(t, L2)
        assert hash_l2 == hash_l0, f"task {t}: padding changed the database"
        assert any(PAD_KEY in o for o in obs_l2), f"task {t}: nothing padded"
        assert any("pad_chars" in e for e in s.trajectory)


def test_e2e_gold_replay_scores_1_at_l2():
    """Full harness path, both frameworks, mock model, task 0 at L2."""
    import os
    from test_e2e_mock import run_framework
    # run_framework points OPENAI_API_BASE at its mock server and leaves it
    # there after stopping the server; restore so later tests are unaffected
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    try:
        records = {fw: run_framework(fw, context_load=L2)
                   for fw in ("langgraph", "openai_sdk")}
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    for fw, r in records.items():
        assert r["error"] is None, r["error"]
        assert r["reward"] == 1.0, f"{fw}: reward {r['reward']} at L2"
        padded = [e for e in r["trajectory"] if e.get("pad_chars")]
        assert padded, f"{fw}: no observation was padded"


def test_single_compact_wired_at_l2():
    """The compaction control runs through the real harness and still scores
    the gold replay 1.0 (the mock replays fixed calls, so this checks wiring,
    not compaction behaviour)."""
    import os
    from test_e2e_mock import run_framework
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    try:
        r = run_framework("langgraph", context_load=L2,
                          architecture="single_compact")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert r["error"] is None, r["error"]
    assert r["reward"] == 1.0
    assert r["architecture"] == "single_compact"


# 4 -------------------------------------------------------------------------

def test_size_within_10_percent():
    s = make_session(0, L2)
    obs_by_tool = {}
    for a in gold_actions(s):
        obs_by_tool.setdefault(a.name, (a.kwargs, s.env.step(a).observation))
    obs_by_tool["list_all_product_types"] = ({}, _list_types(s))
    obs_by_tool["get_user_details"] = (
        {"user_id": "yusuf_rossi_9620"},
        _step(s, "get_user_details", {"user_id": "yusuf_rossi_9620"}))
    for load in (ContextLoad(pad_tokens=500), L1, L2, ContextLoad(pad_tokens=16000)):
        target = load.pad_tokens * CHARS_PER_TOKEN
        for name, (kwargs, obs) in obs_by_tool.items():
            if name not in load.pad_tools:
                continue
            padded, meta = pad_observation(obs, name, kwargs, 0, load, s._catalog)
            assert meta is not None, name
            ratio = meta["pad_chars"] / target
            assert 0.9 <= ratio <= 1.1, (f"{name} at {load.pad_tokens} tokens: "
                                         f"{meta['pad_chars']} chars, ratio {ratio:.2f}")


def _step(s: TauSession, name: str, kwargs: dict) -> str:
    from tau_bench.types import Action
    return s.env.step(Action(name=name, kwargs=kwargs)).observation


def _list_types(s: TauSession) -> str:
    return _step(s, "list_all_product_types", {})


# 5 -------------------------------------------------------------------------

def test_never_padded():
    s = make_session(0, L2)
    cat = s._catalog
    cases = [
        ("get_order_details", "Error: order not found"),          # error string
        ("find_user_id_by_name_zip", "yusuf_rossi_9620"),           # bare id, not listed
        ("calculate", "13.46"),                                     # not listed
        ("exchange_delivered_order_items", json.dumps({"order_id": "#W1"})),  # write
        ("get_user_details", json.dumps([1, 2, 3])),                # JSON but not an object
    ]
    for name, obs in cases:
        out, meta = pad_observation(obs, name, {}, 0, L2, cat)
        assert out == obs and meta is None, f"{name}: should not be padded"


def test_padding_excludes_products_in_observation():
    s = make_session(0, L2)
    for pid, _ in s._catalog[:10]:
        obs = _step(s, "get_product_details", {"product_id": pid})
        _, meta = pad_observation(obs, "get_product_details",
                                  {"product_id": pid}, 0, L2, s._catalog)
        assert pid not in meta["pad_product_ids"]


def test_catalog_needs_products():
    try:
        catalog_records({"flights": {}})
    except ValueError:
        return
    raise AssertionError("airline-style data should be rejected")


# 7 -------------------------------------------------------------------------

def test_context_overflow_is_labelled():
    """A prompt that outgrows the serving window must not be scored as a
    plain agent_error: under load it is the manipulation meeting a serving
    limit, and the runner brackets it like truncation."""
    vllm = ("openai.BadRequestError: Error code: 400 - {'error': {'message': "
            "\"This model's maximum context length is 131072 tokens. However, "
            "you requested 140213 tokens\"}}")
    openai_ = "Error code: 400 - {'error': {'code': 'context_length_exceeded'}}"
    for msg, want in ((vllm, "context_overflow"), (openai_, "context_overflow"),
                      ("Error code: 429 - rate limit reached", "rate_limited"),
                      ("KeyError: 'foo'", "agent_error")):
        s = make_session(0, None)
        assert s.finish(error=msg).terminated_by == want, msg[:40]


def test_select_execution_never_blends_old_runs():
    """analyze_load reads one logical run per dir: a resumed run is merged,
    an older full run sharing the dir (e.g. the pre-fix 3-trial run) is not."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tools"))
    from analyze_load import select_execution

    def ep(task, trial, rid):
        return {"task_index": task, "trial": trial, "run_id": rid}

    old_full = [ep(t, tr, "20261019T000000Z") for t in range(5) for tr in range(3)]
    first = [ep(t, 0, "20261025T100000Z") for t in range(3)]
    resumed = [ep(t, 0, "20261025T120000Z") for t in (3, 4)]
    got = select_execution(old_full + first + resumed)
    assert sorted((e["task_index"], e["trial"]) for e in got) == [(t, 0) for t in range(5)]
    assert {e["run_id"] for e in got} == {"20261025T100000Z", "20261025T120000Z"}

    # a complete newer run replaces an older complete run outright
    rerun = [ep(t, 0, "20261026T000000Z") for t in range(5)]
    got = select_execution(first + resumed + rerun)
    assert {e["run_id"] for e in got} == {"20261026T000000Z"}


# 6 -------------------------------------------------------------------------

def test_yaml_parsing():
    base = ("run_name: t\nframework: langgraph\narchitecture: single\n"
            "models:\n  agent: {name: m}\n")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text(base)
        assert load_config(p).context_load == ContextLoad()
        p.write_text(base + "context_load:\n  pad_tokens: 8000\n"
                     "  pad_tools: [get_order_details]\n")
        cl = load_config(p).context_load
        assert cl.pad_tokens == 8000 and cl.pad_tools == ("get_order_details",)
        for bad in ("  pad_tokens: -1\n", "  pad_source: lorem\n"):
            p.write_text(base + "context_load:\n" + bad)
            try:
                load_config(p)
            except ValueError:
                continue
            raise AssertionError(f"accepted bad context_load: {bad.strip()}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
