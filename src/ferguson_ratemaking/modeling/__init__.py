"""Rating models: fit them, check them, bring them in, and turn them into factors.

``terms``     levels, bands, curves, interactions and factors held fixed
``model``     one model object, fitted or imported; relativities; into plan tables
``fit``       Poisson, Gamma and Tweedie fits, tests, warnings, variable selection
``validate``  holdout, lift, double lift against current rates, A vs E, stability
``importer``  R, SAS, statsmodels and plain coefficient tables, and the match check

Fitting is optional: ``pip install ferguson-ratemaking[glm]``. Using a model that
is already fitted needs nothing extra. ``ferguson_ratemaking.textbook.glm``
converts single coefficients, for textbook examples.
"""
