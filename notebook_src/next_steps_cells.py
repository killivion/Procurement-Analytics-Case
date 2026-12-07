# %% [markdown]
# ## 6 – Possible improvements and next steps
#
# **With the customer (highest value first)**
# - **Clarify the risk notes (E12).** If notes are written when the PO is created and never edited
#   afterwards, they are the strongest predictor by far (3.1) and could enter the model directly.
#   This needs the SAP change history of the text fields.
# - **Confirm the business assumptions** (A1–A14, especially the avoidable share A9 and the work
#   per alarm A2/A12) and the origin of `risk_score` (E8), on which the model relies most.
# - **Pilot** the weekly check list with one buyer team and record what was done per alarm and
#   what happened. This measures the real avoided share and provides labels for retraining.
#
# **Model and process**
# - **Score earlier and keep scoring.** Show the score while the buyer drafts the PO (supplier and
#   lead time can still change), and re-score open POs as reminders, confirmations and partial
#   deliveries arrive – a PO that starts quiet can still drift into risk.
# - **Simplify: `n_items` instead of the PO text.** The text component the model keeps mostly
#   measures the number of items (5.2, r ≈ 0.9). Replacing it by `n_items` would likely separate as
#   well with a simpler, more explainable model – to be confirmed in the CV.
# - **One model per problem type** (late delivery, quality, no response): drivers and the right
#   action differ (expediting vs. incoming inspection). Needs more data per type.
# - **Value downstream damage with customer data** (line stoppage, emergency freight per line or
#   part); today a flat amount per severity (A14) stands in for it.
# - **Better DE/EN text model** (translate before embedding, or fine-tune the encoder on the
#   customer's templates) – worthwhile only once the texts carry real signal.
# - **Operate it:** monitor the risky share and score drift per month, retrain on a fixed schedule
#   on the growing history, and recalibrate the threshold when the team's capacity changes.
