"""Ferguson ratemaking engine: the calculations of a P&C rate filing, from
carrier data to a proposed rating plan and its exhibits.

Start with ``run.filing.FilingRun``; docs/GUIDE.md in the repository has a map.

Conventions
-----------
* Calculations are pure: same inputs, same output, no I/O, no hidden state.
  Only ``run.store``, ``plan.library`` and ``synth`` write files.
* Actuarial judgment ("selections") is always an explicit argument, usually an
  :class:`~ferguson_ratemaking.audit.Selection` so its source and rationale
  travel with it.
* Functions that do multi-step work return a frozen result dataclass holding
  every intermediate value, so exhibits and the audit trail are built from the
  same numbers the indication used.
* Time is measured in decimal years (2024.5 = July 1, 2024), matching the
  textbook's diagrams. Use :func:`~ferguson_ratemaking.timeutil.year_fraction`
  to convert dates.
* No rounding happens inside calculations. Round only when presenting.
"""

__version__ = "0.1.0"
