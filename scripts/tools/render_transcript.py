#!/usr/bin/env python3
"""Render one episode from a tau-bench results file into a clean Markdown transcript.

Reads a single episode (default: the last) from an episodes.jsonl file, builds a
faithful plain-text rendering of its trajectory, then asks an OpenAI model to
reformat that into a readable Markdown document. The model is told to preserve
content exactly and only improve formatting, so tool arguments and observations
are never altered.

Usage:
    export OPENAI_API_KEY=sk-...
    python render_transcript.py results/<run>/episodes.jsonl
    python render_transcript.py results/<run>/episodes.jsonl --index -1 --out transcripts
    python render_transcript.py results/<run>/episodes.jsonl --dry-run   # no API call, prints the raw rendering
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


FORMATTER_SYSTEM_PROMPT = """\
You are a careful formatter. You are given a transcript of one episode from a
tool-use agent benchmark: a customer-service agent talking to a simulated user
while calling tools against an environment.

Reformat it into a clean, readable Markdown document. Rules:
- Preserve every message, tool call, tool argument, and tool result exactly.
- Do NOT invent, summarize away, reorder, or alter any content.
- Use clear role headings (e.g. **User**, **Agent**, **Tool call**, **Tool result**).
- Multi-agent episodes contain DELEGATE / REPORT entries: the supervisor handing
  an instruction to a named worker, and the worker's text report back. Render
  these prominently (e.g. **Supervisor -> lookup agent** and **lookup agent ->
  Supervisor**) and keep the instruction and report text verbatim. Tool calls
  listed between a DELEGATE and its REPORT were made by that worker; keep them
  visually nested inside it.
- Put tool arguments and tool results (JSON) in fenced code blocks.
- Start with a short metadata header (task index, reward, turns, tool calls, how it ended).
- Output ONLY the Markdown. No preamble, no commentary.
"""


def load_episode(path: Path, index: int) -> dict:
    """Return the episode dict at `index` from a JSONL file (default last)."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        sys.exit(f"No episodes found in {path}")
    try:
        raw = lines[index]
    except IndexError:
        sys.exit(f"Index {index} out of range: file has {len(lines)} episode(s)")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        sys.exit(f"Could not parse episode as JSON: {e}")


def render_faithful(ep: dict) -> str:
    """Deterministic, faithful plain rendering of the trajectory and metadata."""
    out: list[str] = ["METADATA:"]
    for key in ("task_index", "reward", "n_agent_turns", "n_tool_calls",
                "n_delegations", "terminated_by", "user_cost"):
        if ep.get(key) is not None:
            out.append(f"  {key}: {ep.get(key)}")
    ri = ep.get("reward_info") or {}
    if ri:
        # tau-bench's own breakdown: which reward gate failed
        out.append(f"  reward_gates: {json.dumps(ri.get('info', {}), ensure_ascii=False)}")
    out.append("")
    out.append("TRAJECTORY:")

    # indent depth tracks delegation nesting so worker tool calls read as
    # belonging to the worker that made them
    depth = 0
    for i, entry in enumerate(ep.get("trajectory", [])):
        role = entry.get("role", "unknown")
        if role == "delegation_end":
            depth = max(0, depth - 1)
        pad = "    " * depth

        if role == "delegation_start":
            out.append(f"[{i}] {pad}DELEGATE -> {entry.get('worker')} AGENT:")
            out.append(f"{pad}    instruction: {entry.get('instruction', '')}")
            depth += 1
        elif role == "delegation_end":
            out.append(f"[{i}] {pad}REPORT <- {entry.get('worker')} AGENT:")
            out.append(f"{pad}    report: {entry.get('report', '')}")
        elif role == "env_terminal":
            out.append(f"[{i}] {pad}ENV TERMINAL via {entry.get('name')} "
                       f"(reward at that point: {entry.get('reward_at_terminal_tool')}) "
                       f"- {entry.get('note', '')}")
        elif role == "tool":
            out.append(f"[{i}] {pad}TOOL CALL: {entry.get('name')}")
            out.append(f"{pad}    args: {json.dumps(entry.get('kwargs', {}), ensure_ascii=False)}")
            out.append(f"{pad}    result: {entry.get('observation', '')}")
        elif role == "system" and "error" in entry:
            out.append(f"[{i}] {pad}ERROR: {entry.get('error')}")
        else:
            out.append(f"[{i}] {pad}{role.upper()}: {entry.get('content', '')}")
        out.append("")

    return "\n".join(out)


def reformat_with_gpt(faithful: str, model: str) -> str:
    """Send the faithful rendering to OpenAI and return the prettified Markdown."""
    from openai import OpenAI  # imported lazily so --dry-run needs no dependency/key

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": FORMATTER_SYSTEM_PROMPT},
            {"role": "user", "content": faithful},
        ],
    )
    return resp.choices[0].message.content or ""


def main() -> None:
    p = argparse.ArgumentParser(description="Render one episode as a Markdown transcript.")
    p.add_argument("results_file", type=Path, help="Path to an episodes.jsonl file")
    p.add_argument("--index", type=int, default=-1, help="Which episode (default -1 = last)")
    p.add_argument("--out", type=Path, default=Path("transcripts"), help="Output folder")
    p.add_argument("--model", default="gpt-4o", help="OpenAI model used for formatting")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the faithful rendering and skip the API call")
    args = p.parse_args()

    if not args.results_file.is_file():
        sys.exit(f"File not found: {args.results_file}")

    ep = load_episode(args.results_file, args.index)
    faithful = render_faithful(ep)

    if args.dry_run:
        print(faithful)
        return

    markdown = reformat_with_gpt(faithful, args.model)

    args.out.mkdir(parents=True, exist_ok=True)
    run_name = args.results_file.parent.name or "run"
    out_path = args.out / f"{run_name}_task{ep.get('task_index', 'x')}_reward{ep.get('reward', 'x')}.md"
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()