#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Query the RCSB Search API v2 to generate or verify ``data/manifests/zikv_pdb_ids.txt``.

Searches RCSB PDB for all entries containing a polymer entity matching the canonical
156-aa ZIKV NS3 protease domain (``cZiPro`` chain B, residues 16-171) above the
configured sequence-identity cutoff, optionally bounded by an ``as_of`` release date.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"

# Canonical 156-aa ZIKV NS3 protease domain (cZiPro B:16-171, matches data/msa/195aa/chain_B).
ZIKV_NS3_PROTEASE_SEQ = (
    "GETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQD"
    "LVSYCGPWKLDAAWDGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTS"
    "GSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGKRE"
)

DEFAULT_OUTPUT = Path("data/manifests/zikv_pdb_ids.txt")


def build_rcsb_query(
    sequence: str,
    identity_cutoff: float,
    evalue_cutoff: float,
    as_of: str | None,
) -> dict[str, Any]:
    """Build an RCSB Search API v2 JSON query payload."""
    seq_node: dict[str, Any] = {
        "type": "terminal",
        "service": "sequence",
        "parameters": {
            "evalue_cutoff": evalue_cutoff,
            "identity_cutoff": identity_cutoff,
            "sequence_type": "protein",
            "value": sequence,
        },
    }
    if as_of:
        query_body: dict[str, Any] = {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                seq_node,
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_accession_info.initial_release_date",
                        "operator": "less_or_equal",
                        "value": f"{as_of}T23:59:59Z",
                    },
                },
            ],
        }
    else:
        query_body = seq_node

    return {
        "query": query_body,
        "request_options": {"return_all_hits": True},
        "return_type": "entry",
    }


def fetch_zikv_pdb_ids(
    identity_cutoff: float = 0.80,
    evalue_cutoff: float = 0.1,
    as_of: str | None = "2026-12-09",
    timeout: int = 30,
) -> list[str]:
    """Return sorted ``pdb_0000xxxx`` identifiers from RCSB Search API v2."""
    payload = build_rcsb_query(
        sequence=ZIKV_NS3_PROTEASE_SEQ,
        identity_cutoff=identity_cutoff,
        evalue_cutoff=evalue_cutoff,
        as_of=as_of,
    )
    req = urllib.request.Request(
        RCSB_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    if not body.strip():
        return []
    result = json.loads(body)
    ids = sorted(
        {f"pdb_{entry['identifier'].strip().lower():0>8}" for entry in result.get("result_set", [])}
    )
    return ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write (or verify) the newline-delimited pdb_0000xxxx list.",
    )
    parser.add_argument(
        "--identity-cutoff",
        type=float,
        default=0.80,
        help="Minimum protein sequence identity cutoff vs. ZIKV NS3 protease (default: 0.80).",
    )
    parser.add_argument(
        "--evalue-cutoff",
        type=float,
        default=0.1,
        help="Maximum sequence search E-value (default: 0.1).",
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default="2026-12-09",
        help=(
            "Optional YYYY-MM-DD release-date upper bound "
            "(default: 2026-12-09 / wwPDB 2026_50; pass '' for latest)."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --output matches RCSB without modifying the file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    as_of = args.as_of.strip() or None
    ids = fetch_zikv_pdb_ids(
        identity_cutoff=args.identity_cutoff,
        evalue_cutoff=args.evalue_cutoff,
        as_of=as_of,
    )
    rendered = "\n".join(ids) + "\n"

    if args.check:
        if not args.output.is_file():
            print(f"Missing target file: {args.output}", file=sys.stderr)
            return 1
        existing = [
            line.strip()
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        added = sorted(set(ids) - set(existing))
        removed = sorted(set(existing) - set(ids))
        if added or removed or existing != ids:
            print(
                f"Drift detected vs. {args.output}: "
                f"rcsb={len(ids)}, existing={len(existing)}, "
                f"added={added}, removed={removed}",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.output} matches RCSB ({len(ids)} ZIKV NS3 entries, as_of={as_of}).")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {len(ids)} ZIKV NS3 entries to {args.output} (as_of={as_of}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
