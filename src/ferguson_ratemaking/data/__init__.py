"""Carrier data in one standard shape, checked, tied out and aggregated.

``schema``     the standard tables, and loading a carrier's file into them
``aggregate``  earned premium and exposure, triangles, large losses, trend series
``summary``    the same inputs from totals and triangles a carrier already has
``checks``     data checks written as data, and the exceptions report
``reconcile``  ties to outside totals, and what the triangles say about reserving

Needs numpy and pandas: ``pip install ferguson-ratemaking[data]``. Names,
addresses and VINs are never needed: columns that are not mapped are dropped.
"""
