"""Filing exhibits, rate pages and state requirements as data.

``sheet``        an exhibit: columns with their own rounding, rows, totals, footnotes
``filing``       the exhibits of a filing run
``california``   California's numbered exhibits: premium trend, fees, catastrophe, rate distribution, customer dislocation
``classplan``    California class plan exhibits 4 to 8
``pages``        current and proposed rate pages with every change marked
``factors``      current, indicated and selected factors side by side
``impact``       rate impact on the book, what drives it, and sample risks worked in full
``consistency``  does every document show the same numbers
``states``       state filing requirements, each with its source and the date it was checked
``model_review`` the NAIC predictive model checklist, answered as far as the numbers go

Nothing here writes files. ``ferguson_ratemaking.documents`` makes Word, Excel
and PDF files from these, so every format shows the same numbers.
"""
