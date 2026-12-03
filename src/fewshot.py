"""Few-shot calibration (response to CP3 feedback: zero-shot LLMs get no
supervision, while the classical baselines learn from ~400 labelled frauds).

Builds K labelled example packets from EARLIER years (1991-1999, before both
the 2000-01 dev split and the 2003-08 test split), half later subject to an
SEC AAER and half not, in exactly the anonymised format of the case packets.
The same examples are shown for every case and every condition, so the only
change versus the zero-shot runs is the in-context supervision.

Leakage guards: example years end in 1999; firms that appear in the dev or
test case sets are excluded, so no example is an earlier year of a firm the
model is later asked about.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

EXAMPLE_YEARS = (1991, 1999)

HEADER = ("Below are {k} labelled examples from earlier years. Each is a DIFFERENT "
          "company from the one under review; half were later subject to an SEC "
          "enforcement action for material misstatement (AAER) and half were not. "
          "Use them to calibrate your judgment.")
OUTCOME = {1: "Outcome: these year-t statements WERE later found materially misstated "
              "(SEC AAER).",
           0: "Outcome: these year-t statements were NOT later subject to an SEC "
              "enforcement action."}


def build_examples(df: pd.DataFrame, k: int, seed: int,
                   exclude_gvkeys: set[int]) -> tuple[str, list[str], list[dict]]:
    """Return (prompt block, example ids for the session log, metadata rows)."""
    from .llm_baseline import sample_cases   # local imports avoid an import cycle
    from .run_agent import build_packet

    pool = df[df.fyear.between(*EXAMPLE_YEARS) & ~df.gvkey.isin(exclude_gvkeys)]
    pool = pool.assign(fyear_prev=pool.fyear - 1)
    prior = df[data.RAW_VARS + ["gvkey", "fyear"]].rename(columns={"fyear": "fyear_prev"})
    ex = sample_cases(pool, prior, k, seed)
    rng = np.random.default_rng(seed + 1000)
    blocks, ids, meta = [HEADER.format(k=len(ex))], [], []
    for i, row in ex.iterrows():
        row = pd.to_numeric(row, errors="coerce")
        packet = build_packet(row, float(rng.uniform(0.5, 2.0)))
        blocks.append(f"--- Example {i + 1} ---\n{packet}\n{OUTCOME[int(row.misstate)]}")
        ids.append(f"X:{i + 1}")
        meta.append({"example": i + 1, "gvkey": int(row.gvkey), "fyear": int(row.fyear),
                     "label": int(row.misstate)})
    return "\n\n".join(blocks), ids, meta
