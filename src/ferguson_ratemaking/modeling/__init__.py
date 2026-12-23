"""Rating models: fit them, check them, bring them in, and turn them into factors.

``terms``     levels, bands, curves, interactions and factors held fixed
``model``     one model object, fitted or imported; relativities; into plan tables
``fit``       Poisson, Gamma and Tweedie fits, tests, warnings, variable selection
``validate``  holdout, lift, double lift against current rates, A vs E, stability
``importer``  R, SAS, statsmodels and plain coefficient tables, and the match check

Optional: ``pip install ferguson-ratemaking[glm]``. The rest of the package does
not import this one. ``ferguson_ratemaking.glm`` still converts single
coefficients and needs nothing extra.
"""
