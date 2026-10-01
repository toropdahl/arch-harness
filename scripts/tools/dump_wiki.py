#!/usr/bin/env python3
"""Write each tau-bench domain policy ("wiki") to a file for reading and editing.

The wiki is the domain policy every agent currently receives verbatim in its
system prompt. In the multi-agent architectures that is a problem: the wiki is
written for a single customer-facing agent, so a worker that receives it
believes it is talking to the customer and must authenticate them -- using
tools it does not have.

Writes two files per domain:

    <env>_wiki.md             the policy verbatim, for editing into role-specific
                              versions
    <env>_wiki_sections.md    one row per heading: size, and counts of the
                              signals that matter for splitting it -- read
                              verbs, write verbs, and customer-facing language

The counts are evidence, not a verdict: which role needs which section is a
judgement call, and the verb counts alone get it wrong (write verbs saturate
the whole document, preamble included). Read the sections.

Usage:
    python scripts/tools/dump_wiki.py                 # retail + airline -> wiki/
    python scripts/tools/dump_wiki.py --env retail --out wiki
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness.architectures.multi_common import (  # noqa: E402
    READ_PREFIXES, WRITE_PREFIXES,
)

DOMAINS = ("retail", "airline")

# verbs the wiki uses in prose, derived from the partition's own prefixes
READ_VERBS = tuple(p.rstrip("_") for p in READ_PREFIXES)
WRITE_VERBS = tuple(p.rstrip("_") for p in WRITE_PREFIXES)
# language that only makes sense for the agent actually talking to the customer
SUPERVISOR_MARKERS = ("authenticate", "identity", "conversation", "transfer",
                      "human agent", "confirm", "user id via email")


def load(env_name: str) -> tuple[str, list[str]]:
    """Return (wiki text, tool names) without constructing a full env."""
    wiki = __import__(f"tau_bench.envs.{env_name}.wiki", fromlist=["WIKI"]).WIKI
    tools_mod = __import__(f"tau_bench.envs.{env_name}.tools", fromlist=["ALL_TOOLS"])
    names = [t.get_info()["function"]["name"] for t in tools_mod.ALL_TOOLS]
    return wiki, sorted(names)


def split_sections(wiki: str) -> list[tuple[str, int, list[str]]]:
    """[(heading, start_line, body_lines)] -- text before the first heading is
    reported under the document title."""
    sections: list[tuple[str, int, list[str]]] = []
    heading, start, body = "(preamble)", 0, []
    for i, line in enumerate(wiki.splitlines()):
        if line.strip().startswith("#"):
            if body or sections:
                sections.append((heading, start, body))
            heading, start, body = line.strip(), i, []
        else:
            body.append(line)
    sections.append((heading, start, body))
    return sections


def signals(text: str) -> dict[str, int]:
    """Counts of the three signals relevant to splitting a section."""
    low = text.lower()
    return {
        "read": sum(low.count(v) for v in READ_VERBS),
        "write": sum(low.count(v) for v in WRITE_VERBS),
        "customer_facing": sum(low.count(m) for m in SUPERVISOR_MARKERS),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="all", choices=(*DOMAINS, "all"))
    ap.add_argument("--out", type=Path, default=Path("wiki"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    targets = DOMAINS if args.env == "all" else (args.env,)

    for env_name in targets:
        wiki, tool_names = load(env_name)

        raw_path = args.out / f"{env_name}_wiki.md"
        raw_path.write_text(wiki, encoding="utf-8")
        print(f"wrote {raw_path}  ({len(wiki)} chars, {len(wiki.splitlines())} lines)")

        rows = []
        for heading, start, body in split_sections(wiki):
            text = "\n".join(body)
            named = [n for n in tool_names if n in text]
            rows.append((heading, start, text, signals(heading + "\n" + text), named))

        lines = [
            f"# {env_name} wiki — section map",
            "",
            f"Total policy: **{len(wiki)} chars**, currently sent verbatim to every "
            f"agent in its system prompt.",
            "",
            "`suggested role` is a reading aid from verb counts, not a decision.",
            "",
            "| # | section | line | chars | read verbs | write verbs "
            "| customer-facing | tool names in text |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for i, (h, start, text, sig, named) in enumerate(rows):
            lines.append(
                f"| {i} | {h.lstrip('# ') or '(preamble)'} | {start} | {len(text)} "
                f"| {sig['read']} | {sig['write']} | {sig['customer_facing']} "
                f"| {', '.join(named) or '—'} |")
        lines += ["",
                  "No tool names appear verbatim anywhere in the policy: it is written "
                  "in prose about actions, so sections cannot be mapped to tools "
                  "mechanically.", "",
                  "## Sections verbatim", ""]
        for i, (h, start, text, sig, named) in enumerate(rows):
            lines += [f"### [{i}] {h.lstrip('# ') or '(preamble)'}",
                      f"*line {start} · {len(text)} chars · read {sig['read']} · "
                      f"write {sig['write']} · customer-facing "
                      f"{sig['customer_facing']}*", "",
                      "```", text.strip(), "```", ""]
        sec_path = args.out / f"{env_name}_wiki_sections.md"
        sec_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote {sec_path}  ({len(rows)} sections)")


if __name__ == "__main__":
    main()
