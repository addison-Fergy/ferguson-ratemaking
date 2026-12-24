"""One connected filing run: from checked data to a proposed rating plan.

``factors``   current, indicated and selected rating factors, from a model or a one-way analysis
``approvals`` who approved each judgment, and whether it still stands
``methods``   pure premium and California methods, modeled catastrophe, reinsurance, target return, trend tests
``readiness`` what the files at hand are enough for, and what more would add
``graph``   steps that recompute only when something they use changed, with a log
``choices`` judgments: the value, who chose it and why, and what else it could be
``filing``  the steps of a rate filing, by coverage, for any line and state
``store``   saved runs that can be replayed and proved the same

Needs ``pip install ferguson-ratemaking[data]``.
"""
