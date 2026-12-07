# %% [markdown]
# ## 0 – Setup and data loading
#
# **How this notebook is organised** (it follows the case skeleton):
#
# | Section | Content |
# |---|---|
# | 0 | Setup and loading of the four tables (Supabase) |
# | 1 | Data and process understanding: schemas, quality, volumes, events, texts |
# | 2 | Framing decisions, risk label, PO-level dataset, first look at useful features |
# | 3 | NLP: what the texts contain, `po_text`, text representation |
# | 4 | Machine learning: feature screening, CV, baselines vs. models, € threshold, one-time test |
# | 5 | Evaluation and business interpretation |
# | 6 | Possible improvements and next steps |
# | 7 | Appendix – additional checks, not needed to follow the main line |
#
# **Short version:** see the conclusions in 5.4. Key numbers are written to `results/`, figures to `figures/`. **All € values rest on labelled
# assumptions** (A1–A14 in 4.6).
