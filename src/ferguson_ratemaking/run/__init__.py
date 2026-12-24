"""One connected filing run: from checked data to a proposed rating plan.

``graph``   steps that recompute only when something they use changed, with a log
``choices`` judgments: the value, who chose it and why, and what else it could be
``filing``  the steps of a rate filing, by coverage, for any line and state
``store``   saved runs that can be replayed and proved the same

Needs ``pip install ferguson-ratemaking[data]``.
"""
