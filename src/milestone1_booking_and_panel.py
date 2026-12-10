"""
Milestone 1, Sections 9-11: booking decision, monthly behaviour and
deterioration flag.

Runs from the last cell of notebooks/01_portfolio_generation_and_audit.ipynb,
after Sections 1-8. It uses `applicants`, `true_pd_12m`, `observable_features`,
`N_APPLICANTS`, `SEED` and `RAW_DATA_PATH` from the notebook.

Creates:
    data/raw/sme_booking_decision.csv
    data/raw/sme_onbook_portfolio.csv
    data/raw/sme_behavioural_panel.csv

Separate random generators (SEED + 2 and SEED + 3) are used, so the applicant
file and every result from Sections 1-8 stay unchanged.
"""


# -----------------------------------------------------------------------------
# Section 9: Booking decision
# A real lender approves on perceived risk, imperfectly. Booking is simulated
# from the hidden true PD plus noise, so riskier applicants are less likely to
# be booked. `booked` is a post-decision outcome and is never a model input.
# -----------------------------------------------------------------------------


# A separate generator keeps the booking decision reproducible and leaves
# every draw made earlier in this notebook untouched.
booking_rng = np.random.default_rng(SEED + 2)

APPROVAL_INTERCEPT = 2.20
APPROVAL_PD_WEIGHT = -6.00
APPROVAL_NOISE_SCALE = 0.50

booking_logit = (
    APPROVAL_INTERCEPT
    + APPROVAL_PD_WEIGHT * true_pd_12m
    + booking_rng.normal(0, APPROVAL_NOISE_SCALE, N_APPLICANTS)
)

approval_probability = 1 / (1 + np.exp(-booking_logit))

applicants["booked"] = booking_rng.binomial(
    n=1,
    p=approval_probability,
).astype(int)

booking_summary = (
    applicants
    .assign(
        decision=np.where(
            applicants["booked"] == 1,
            "Booked",
            "Not booked",
        )
    )
    .groupby("decision")
    .agg(
        applicant_count=("applicant_id", "count"),
        default_rate=("default_12m", "mean"),
        average_dscr=("dscr", "mean"),
        average_utilization=("utilization", "mean"),
        average_bureau_score=("bureau_score", "mean"),
    )
    .round(4)
)

booked_default_rate = applicants.loc[
    applicants["booked"] == 1, "default_12m"
].mean()

declined_default_rate = applicants.loc[
    applicants["booked"] == 0, "default_12m"
].mean()

assert applicants["booked"].isin([0, 1]).all()
assert 0.55 < applicants["booked"].mean() < 0.80, "Approval rate is implausible."
assert booked_default_rate < declined_default_rate, \
    "The booking decision is not risk-based."

print(f"Approval rate: {applicants['booked'].mean():.2%} "
      f"({applicants['booked'].sum():,} of {N_APPLICANTS:,})")
print()
print(f"Default rate, all applicants: {applicants['default_12m'].mean():.2%}")
print(f"Default rate, booked:         {booked_default_rate:.2%}")
print(f"Default rate, declined:       {declined_default_rate:.2%}")
print(f"Declined applicants default {declined_default_rate / booked_default_rate:.2f}x "
      f"as often as booked applicants.")
print()
print("On a real portfolio the declined row cannot be measured.")

display(booking_summary)


# -----------------------------------------------------------------------------
# Section 10: 24-month behavioural panel for booked accounts
# Utilisation starts near application utilisation and drifts each month;
# higher-PD accounts drift upward faster. Also generates days past due,
# deposit inflows and overdrafts.
# -----------------------------------------------------------------------------


panel_rng = np.random.default_rng(SEED + 3)

PANEL_MONTHS = 24

# Delinquency settings. Tuned so roughly 28% of accounts touch 1+ DPD at some
# point in 24 months, and under 2% of account-months are delinquent.
DPD_BASE_PROBABILITY = 0.0015
DPD_PD_WEIGHT = 0.070
DPD_STRESS_WEIGHT = 0.035
DPD_BUCKETS = np.array([15, 30, 60, 90])
DPD_BUCKET_WEIGHTS = np.array([0.50, 0.30, 0.14, 0.06])

book = (
    applicants[applicants["booked"] == 1]
    .reset_index(drop=True)
    .copy()
)

number_of_accounts = len(book)

# The hidden PD drives the simulation but is never exported.
book_true_pd = true_pd_12m[applicants["booked"].to_numpy() == 1]

credit_limit = book["requested_amount"].to_numpy().astype(float)

opening_utilization = np.clip(
    book["utilization"].to_numpy()
    + panel_rng.normal(0, 0.05, number_of_accounts),
    0.02,
    0.98,
)

monthly_drift = (book_true_pd - book_true_pd.mean()) * 0.020
monthly_revenue = book["annual_revenue"].to_numpy() / 12.0

utilization_path = np.zeros((number_of_accounts, PANEL_MONTHS))
monthly_rows = []

for month in range(PANEL_MONTHS):

    utilization_now = np.clip(
        opening_utilization
        + (
            panel_rng.normal(0, 0.030, number_of_accounts)
            + monthly_drift
        ) * month,
        0.0,
        1.25,
    )

    utilization_path[:, month] = utilization_now

    account_is_stressed = utilization_now > 0.90

    delinquency_probability = np.clip(
        DPD_BASE_PROBABILITY
        + DPD_PD_WEIGHT * book_true_pd
        + DPD_STRESS_WEIGHT * account_is_stressed,
        0,
        0.60,
    )

    is_delinquent = (
        panel_rng.random(number_of_accounts) < delinquency_probability
    )

    days_past_due = np.where(
        is_delinquent,
        panel_rng.choice(
            DPD_BUCKETS,
            size=number_of_accounts,
            p=DPD_BUCKET_WEIGHTS,
        ),
        0,
    ).astype(int)

    deposit_inflow = np.clip(
        monthly_revenue
        * panel_rng.uniform(0.60, 1.20, number_of_accounts)
        * (1 - 0.30 * (utilization_now > 0.95)),
        0,
        None,
    ).round(-2)

    overdraft_count = panel_rng.poisson(
        np.clip(utilization_now - 0.80, 0, None) * 3
    ).astype(int)

    monthly_rows.append(
        pd.DataFrame({
            "applicant_id": book["applicant_id"].to_numpy(),
            "month_index": month,
            "credit_limit": credit_limit.round(-3),
            "outstanding_balance": (utilization_now * credit_limit).round(-2),
            "utilization_onbook": utilization_now.round(4),
            "days_past_due": days_past_due,
            "deposit_inflow": deposit_inflow,
            "overdraft_count": overdraft_count,
        })
    )

behavioural_panel = pd.concat(monthly_rows, ignore_index=True)

assert len(behavioural_panel) == number_of_accounts * PANEL_MONTHS, \
    "Panel rows must equal accounts x months."
assert behavioural_panel.isna().sum().sum() == 0
assert behavioural_panel["days_past_due"].ge(0).all()

print(f"Behavioural panel: {len(behavioural_panel):,} rows "
      f"({number_of_accounts:,} accounts x {PANEL_MONTHS} months)")
print(f"Account-months delinquent: "
      f"{(behavioural_panel['days_past_due'] > 0).mean():.2%}")

display(behavioural_panel.head())


# -----------------------------------------------------------------------------
# Section 10C: On-book summary and the deterioration flag (Milestone 4 target)
# -----------------------------------------------------------------------------

utilization_recent = utilization_path[:, -3:].mean(axis=1)
utilization_trend = utilization_path[:, -1] - utilization_path[:, 0]

leverage_standardised = (
    (book["leverage"].to_numpy() - book["leverage"].mean())
    / book["leverage"].std()
)

deterioration_logit = (
    -2.40
    + 3.00 * book_true_pd
    + 2.00 * np.clip(utilization_recent - 0.85, 0, None)
    + 1.50 * np.clip(utilization_trend, 0, None)
    + 0.40 * leverage_standardised
    + panel_rng.normal(0, 0.40, number_of_accounts)
)

book["deterioration_next_6_12mo"] = panel_rng.binomial(
    n=1,
    p=1 / (1 + np.exp(-deterioration_logit)),
).astype(int)

book["credit_limit"] = credit_limit.round(-3)
book["utilization_onbook"] = utilization_recent.round(4)
book["utilization_trend_24m"] = utilization_trend.round(4)
book["current_balance"] = (utilization_recent * credit_limit).round(-2)

panel_aggregates = (
    behavioural_panel
    .groupby("applicant_id")
    .agg(
        max_days_past_due=("days_past_due", "max"),
        months_delinquent_24m=("days_past_due", lambda s: (s > 0).sum()),
        overdrafts_24m=("overdraft_count", "sum"),
        average_deposit_inflow=("deposit_inflow", "mean"),
    )
    .reset_index()
)

book = book.merge(panel_aggregates, on="applicant_id", how="left")

book["tenure_months"] = np.minimum(
    book["credit_history_months"].to_numpy(),
    panel_rng.integers(6, 60, number_of_accounts),
)

assert book["deterioration_next_6_12mo"].isin([0, 1]).all()
assert book["applicant_id"].is_unique
assert book.isna().sum().sum() == 0

print(f"On-book accounts: {len(book):,}")
print(f"Deterioration rate (6-12 months): "
      f"{book['deterioration_next_6_12mo'].mean():.2%}")
print(f"Accounts ever 1+ DPD in 24 months: "
      f"{(book['max_days_past_due'] > 0).mean():.1%}")
print(f"Mean utilisation, last 3 months: {utilization_recent.mean():.3f} "
      f"(opened at {opening_utilization.mean():.3f})")


# -----------------------------------------------------------------------------
# Section 11: Export (hidden risk variables are checked out of every file)
# -----------------------------------------------------------------------------

# sme_applicant_portfolio.csv is deliberately NOT rewritten, so Notebook 2
# keeps running exactly as it does today. The booking decision goes to its
# own file and is joined only where it is needed.

HIDDEN_COLUMNS = {
    "latent_logit",
    "true_pd_12m",
    "random_risk_noise",
    "booking_logit",
    "approval_probability",
    "deterioration_logit",
}

booking_decision = applicants[["applicant_id", "booked"]].copy()

onbook_columns = (
    ["applicant_id"]
    + observable_features
    + [
        "credit_limit",
        "current_balance",
        "utilization_onbook",
        "utilization_trend_24m",
        "tenure_months",
        "max_days_past_due",
        "months_delinquent_24m",
        "overdrafts_24m",
        "average_deposit_inflow",
        "default_12m",
        "deterioration_next_6_12mo",
    ]
)

onbook_portfolio = book[onbook_columns].copy()

for frame, name in [
    (booking_decision, "booking_decision"),
    (onbook_portfolio, "onbook_portfolio"),
    (behavioural_panel, "behavioural_panel"),
]:
    assert HIDDEN_COLUMNS.isdisjoint(frame.columns), \
        f"A hidden risk variable leaked into {name}."

booking_path = RAW_DATA_PATH / "sme_booking_decision.csv"
onbook_path = RAW_DATA_PATH / "sme_onbook_portfolio.csv"
panel_path = RAW_DATA_PATH / "sme_behavioural_panel.csv"

booking_decision.to_csv(booking_path, index=False)
onbook_portfolio.to_csv(onbook_path, index=False)
behavioural_panel.to_csv(panel_path, index=False)

for path in [booking_path, onbook_path, panel_path]:
    size_mb = path.stat().st_size / (1024 ** 2)
    print(f"Saved {path.name:<32} {size_mb:>6.2f} MB")

print()
print("sme_applicant_portfolio.csv was not modified. Notebook 2 is unaffected.")