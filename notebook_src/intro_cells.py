# %% [markdown]
# ## Executive Summary
#
# **Question.** Can we tell, at the moment a purchase order is created, which POs will run into a
# serious problem (late delivery, quality issue, unresponsive supplier with severity ≥ 3) – early
# enough for buyers to act?
#
# **Answer: yes, partly – and it pays under stated assumptions.** On the held-out test period
# (Dec 2024 – Mar 2025, 1,146 POs, 14.5 % risky):
# - The model flags 16 % of POs. **28 % of the flagged POs turn risky – twice the base rate** – and
#   the alarms cover 31 % of the risky POs and 38 % of the euros at risk.
# - Ranked by expected € loss and limited to the buyers' capacity (≤ 20 % of POs), it yields
#   **≈ 29 k€ net value in four months** (95 % interval 17–42 k€), against ≈ 7.5 k€ for the supplier
#   `risk_score` alone and ≈ 6.4 k€ for a random 20 %. *All € figures rest on labelled assumptions*
#   (A1–A14 in 4.6; sensitivity in 7.3).
# - The model sharpens the supplier `risk_score` with PO size and history (PR-AUC – ranking quality on the risky POs – 0.25 vs. 0.21; random ≈ 0.14); **ranking the
#   alarms by expected € loss** adds about as much value again (≈ 18 → 29 k€).
# - **Per year** (5.4): PO problems cost ≈ 0.7 M€, about 6 % of the ≈ 11 M€ order value (2024).
#   Scaled from the test months, the check list is worth **≈ 87 k€ net per year** (52–128 k€) for
#   ≈ 11 checks a week; each € of review effort avoids ≈ 3.3 € of problem cost. Of the ≈ 125 k€
#   avoided, ≈ 96 k€ is direct (handling time, loss on the PO value) and ≈ 28 k€ downstream damage
#   (rework, emergency freight; A14), minus ≈ 38 k€ review effort.
#
# **Drivers.** The supplier (`risk_score`), the size of the PO (value, number of items) and the
# order template text. Countries, document types and single words add little. Five of the 20
# supplier entities (10 company groups, each with a German and an English entity) lose clearly more of
# their order value to problems (≈ 8–10 % vs. 6 %, 5.4); two of them belong to the Zeta group.
#
# **Biggest open lever.** Buyers' free-text risk notes predict almost perfectly but may be written
# after a problem occurred; they are excluded until the customer confirms when they are written (3.1, 6).

# %% [markdown]
# ## 0 – Setup and Data Loading
#
# **How this notebook is organised** (it follows the five tasks of the case):
#
# | Section | Content |
# |---|---|
# | 0 | Setup and loading of the four tables (Supabase) |
# | 1 | Data and process understanding: schemas, quality, volumes, events, texts |
# | 2 | Framing decisions, risk label, PO-level dataset `df_po`, first look at useful features |
# | 3 | NLP: what the texts contain, `po_text`, text representation |
# | 4 | Machine learning: feature screening, CV, baselines vs. models, € threshold, one-time test |
# | 5 | Evaluation and business interpretation, annual impact and supplier hotspots |
# | 6 | Possible improvements and next steps |
# | 7 | Appendix – additional checks and an index of all decisions (E1–E14), not needed to follow the main line |
#
# **Short version:** Executive Summary above; full conclusions in 5.5. Key numbers are written to `results/`, figures to `figures/`. **All € values rest on labelled
# assumptions** (A1–A14 in 4.6).
