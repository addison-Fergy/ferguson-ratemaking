"""Synthetic carrier data generator (data model doc, section 4.5).

Steps built so far:

1. ``config``: line templates and carrier files, validated.
2. ``book``: draw the starting book (policies, drivers, vehicles) with a
   Gaussian copula and calibrate its mix to filed exhibits by iterative
   proportional updating.

Everything here is fictional and labelled synthetic. Needs the ``synth``
extra (numpy, pandas, scipy).
"""
from .config import SIZE_LADDER, CarrierConfig, ConfigError, LineTemplate, load_carrier, load_template

__all__ = ["SIZE_LADDER", "CarrierConfig", "ConfigError", "LineTemplate", "load_carrier", "load_template"]
