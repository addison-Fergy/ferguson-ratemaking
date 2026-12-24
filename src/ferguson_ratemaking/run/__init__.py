"""One connected filing run: from checked data to a proposed rating plan.

Start with ``filing.FilingRun``. The rest of the package, in the order a run uses it:

``settings``          what the run is asked to do, and a starting point for every judgment
``choices``           a judgment: the value, who chose it and why, and what else it could be
``graph``             steps that recompute only when something they use changed, with a log
``steps``             every step in order, with what it uses
``steps_experience``  data checks, premium, losses, development, trend, ultimates
``steps_indication``  expenses, loads, profit, the indication and the filed change
``methods``           pure premium and California methods, modeled catastrophe, reinsurance, target return, trend tests
``factors``           current, indicated and selected rating factors, from a model or a one-way analysis
``results``           what the steps give back
``readiness``         what the files at hand are enough for, and what more would add
``approvals``         who approved each judgment, and whether it still stands
``compare``           what differs between two runs
``store``             saved runs that can be replayed and proved the same
"""
