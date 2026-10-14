"""Slicing the tau-bench domain policy per role.

The wiki is written in second person to the ONE agent talking to the customer.
Handed verbatim to a worker it produced a deadlock: the transaction agent read
"you have to authenticate the user identity" and demanded an email address from
the supervisor, using tools it does not have.

The policy text itself is benchmark content and is never rewritten here --
altering domain facts would invalidate the comparison. Only the selection of
sections changes; prompts.WORKER_ROLE_FRAME explains how to read what remains.
"""

from __future__ import annotations

from .roles import LOOKUP, SUPERVISOR, TRANSACTION


def split_policy(wiki: str) -> tuple[str, dict[str, str]]:
    """Split a wiki into (conversational preamble, {heading: section text}).

    Sections are level-2 headings; deeper headings stay inside their parent.
    Everything before the first level-2 heading is the preamble.
    """
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in wiki.splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            current = stripped[3:].strip()
            sections[current] = []
        elif current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    return ("\n".join(preamble).strip(),
            {k: "\n".join(v).strip() for k, v in sections.items()})


def _domain_facts_key(sections: dict[str, str]) -> str | None:
    """The section carrying neutral domain facts ("Domain basic" in retail,
    "Domain Basic" in airline). Falls back to the first section."""
    for key in sections:
        if "domain basic" in key.lower():
            return key
    return next(iter(sections), None)


def policy_for_role(role: str, wiki: str) -> str:
    """The slice of the domain policy a role should actually be given.

    supervisor   the full policy, unchanged -- it genuinely IS the agent the
                 preamble addresses: it authenticates, holds the conversation,
                 obtains confirmation and decides on escalation.
    lookup       domain facts only. It reads data; none of the action policy
                 or conversational policy applies to it.
    transaction  domain facts + the action sections, WITHOUT the preamble, so
                 it keeps the rules that constrain a write (legal statuses,
                 required fields, once-only actions) and loses the
                 instruction to authenticate a customer it cannot talk to.
    """
    if role == SUPERVISOR:
        return wiki
    _, sections = split_policy(wiki)
    facts_key = _domain_facts_key(sections)
    if role == LOOKUP:
        return (f"## {facts_key}\n\n{sections[facts_key]}"
                if facts_key else wiki)
    if role == TRANSACTION:
        return "\n\n".join(f"## {k}\n\n{v}" for k, v in sections.items())
    raise ValueError(f"unknown role: {role!r}")
