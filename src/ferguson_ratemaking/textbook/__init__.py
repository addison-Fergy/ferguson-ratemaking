"""Reference versions, kept to reproduce textbook and filing examples line by line.

New work should use the full versions, which the filing run is built on:

``rating_plan``  a flat rating plan, one record per policy   ->  ``ferguson_ratemaking.plan``
``base_rate``    base rate and off-balance formulas          ->  ``ferguson_ratemaking.plan.balance``
``glm``          single coefficients to rating factors       ->  ``ferguson_ratemaking.modeling``

The old import paths (``ferguson_ratemaking.glm`` and so on) still work.
"""
