# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 12: The forecast
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** The chance of a stop at the interim and of a MACE-4 win by the full analysis, combining every input of steps 01-11.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("12", globals())  # run steps 01 to 11 silently, once per kernel
THIS_STEP = "12"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 12. The forecast
#
# **The question.** The chance of a stop at the interim and of a MACE-4 win by the full analysis, combining every input of steps 01-11.

# %% [markdown]
# ## Section 9. The chance of stopping and of success
#
# **The question.** What is the chance that PREVAIL stops for efficacy at the interim, and the chance that it wins on
# MACE-4 by the full analysis?
#
# **Why it matters.** These are the two decisions this report forecasts.
#
# **What we do.** We simulate 200,000 possible worlds. Each world draws every uncertain input (Sections 2 and 5),
# computes the true hazard ratios, and then draws the noisy test results at the interim and at the final. The share of
# worlds that stop is the **predictive chance of stopping**: the chance before we see any data, averaged over what we do
# not know. The **conditional power** is the chance of a win given a specific interim result.
#
# **Toy example: conditional power.** At the interim (1,200 events) the observed z is 2.0, just below the 2.576 bar.
# The final has 1,530 events and needs z > 1.99. If the true effect equals the observed one (log HR 0.115), the extra
# 330 events add an expected z of 0.115 × √330 / 2 = 1.05. The final z is the weighted sum
# (√1,200 × 2.0 + √330 × noise-plus-1.05) / √1,530. The chance it exceeds 1.99 is about 72%.

# %%
toy_zi, toy_di, toy_df, toy_zf = 2.0, 1200, 1530, 1.99  # toy: interim z, interim events, final events, final bar
toy_theta = 2 * toy_zi / np.sqrt(toy_di)  # toy: effect (log HR, benefit positive) if the trend continues
toy_mean_inc = toy_theta * np.sqrt(toy_df - toy_di) / 2  # toy: expected z of the extra events
toy_cp = stats.norm.sf((toy_zf * np.sqrt(toy_df) - np.sqrt(toy_di) * toy_zi - np.sqrt(toy_df - toy_di) * toy_mean_inc) / np.sqrt(toy_df - toy_di))  # toy: conditional power
print(f"Toy conditional power: {toy_cp:.0%} (trend effect HR {np.exp(-toy_theta):.3f})")  # toy result

# %% [markdown]
# **How the numbers here are made.** Per world: (1) a later event rate (3.0-4.2), an interim date (1 November to
# 31 December 2026) and a final/interim event ratio (1.25-1.30), giving the event counts and the follow-up years of the
# events; (2) the lipid fall after year 1 (24.0-30.2%), its yearly loss (0-4%) and its worth (Normal, 0.78 ± 0.15,
# cut at 1.0); (3) the delivery factor k (Normal, 0.59 ± 0.20, cut at 0); (4) the MACE-3 share (0.50-0.65); (5) a 10% chance of no benefit;
# (6) the noise of each test, with the right correlations; (7) a weight from BROADWAY's MACE result (Section 5.5).
# All draws use the model's random stream with seed 20261208.

# %%
P_NULL = 0.10  # chance that obicetrapib has no benefit at all (modelling choice)
S3_LO, S3_HI = 0.50, 0.65  # MACE-3 share of MACE-4 events (modelling choice from the Section 6 table)
STROKE_SHARE = float(489 / (1048 + 489))  # stroke share of MACE-3: REVEAL placebo, ischaemic stroke / (coronary death or MI + stroke)
BASE = dict(lam2_lo=LAM2_LO, lam2_hi=LAM2_HI, ratio_lo=1.25, ratio_hi=1.30, l_late_lo=L_LATE_LO, l_late_hi=L_LATE_HI,
            att_lo=ATT_LO, att_hi=ATT_HI, worth="normal", worth_mean=WORTH_MEAN, worth_sd=WORTH_SD, m_lo=M_LOW, m_hi=1.0,
            k_mean=K_MEAN, k_sd=K_SD, p_null=P_NULL, ctt_table="by_year",
            s3_lo=S3_LO, s3_hi=S3_HI, rule4="p01_two_sided", rule3="obrien_fleming", lag=True,
            ldl_year1=LDL_YEAR1, use_broadway=True, rho_scale=1.0,
            mace3="ratio", r3_mean=R3_MEAN, r3_sd=R3_SD)  # main settings; Section 11 changes one at a time
rng = np.random.default_rng(SEED)  # the model's random stream
DRAWS = {name: rng.random(N_WORLDS) for name in ["lam2", "date", "ratio", "l_late", "att", "m", "s3", "null"]}  # uniform draws
DRAWS.update({name: rng.standard_normal(N_WORLDS) for name in ["k", "e4", "e3", "e4_inc", "e3_inc"]})  # Normal draws
DRAWS["r3"] = rng.standard_normal(N_WORLDS)  # Normal draw for MACE-3's log ratio (added in v02, after the v01 draws)
print(f"Stroke share of MACE-3: {STROKE_SHARE:.2f}")  # print


def forecast(s, d=DRAWS):
    """Simulate the possible worlds for settings `s` with draws `d`; return a dict of per-world arrays."""
    n = len(d["lam2"])  # number of worlds
    lam2 = s["lam2_lo"] + (s["lam2_hi"] - s["lam2_lo"]) * d["lam2"]  # later event rate
    j = np.clip(np.rint((lam2 - LAM2_GRID[0]) / LAM2_STEP).astype(int), 0, len(LAM2_GRID) - 1)  # grid row
    i_int = np.rint(I_WIN0 + d["date"] * (I_WIN1 - I_WIN0)).astype(int)  # interim cutoff day
    d4i = COUNT_GRID[j, i_int]  # MACE-4 events at the interim
    target = d4i * (s["ratio_lo"] + (s["ratio_hi"] - s["ratio_lo"]) * d["ratio"])  # MACE-4 events at the final
    i_fin = np.empty(n, dtype=int)  # final cutoff day
    for jj in np.unique(j):  # one later rate at a time
        sel = j == jj  # worlds with this rate
        i_fin[sel] = np.searchsorted(COUNT_GRID[jj], target[sel])  # first day the count reaches the target
    i_fin = np.minimum(i_fin, len(DATE_GRID) - 1)  # stay inside the calendar
    d4f = COUNT_GRID[j, i_fin]  # MACE-4 events at the final
    y_int, y_fin = YEAR_GRID[j, i_int], YEAR_GRID[j, i_fin]  # events by follow-up year (worlds x 6)
    w_int = y_int / y_int.sum(1, keepdims=True)  # follow-up-year weights of interim events
    w_inc = (y_fin - y_int) / (y_fin - y_int).sum(1, keepdims=True)  # weights of the events added after the interim
    w_fin = y_fin / y_fin.sum(1, keepdims=True)  # weights of all final events
    l_late = s["l_late_lo"] + (s["l_late_hi"] - s["l_late_lo"]) * d["l_late"]  # LDL-C fall after year 1, percent
    att = s["att_lo"] + (s["att_hi"] - s["att_lo"]) * d["att"]  # yearly loss of effect
    years = np.arange(1, 6)  # follow-up years after the first
    pct = np.column_stack([np.full(n, s["ldl_year1"]), l_late[:, None] * (1 - att[:, None]) ** (years[None, :] - 1)])  # fall by year (worlds x 6)
    if s["worth"] == "normal":  # main: Normal around the apoB reading (Section 5.1), cut at 0 and 1
        worth = np.clip(s["worth_mean"] + s["worth_sd"] * stats.norm.ppf(d["m"]), 0.0, 1.0)  # lipid worth
    else:  # v01: even between m_lo and m_hi
        worth = s["m_lo"] + (s["m_hi"] - s["m_lo"]) * d["m"]  # lipid worth
    dmmol = BASE_LDL_MMOL * pct / 100 * worth[:, None]  # effective LDL-C lowering by year, mmol/L
    k = np.clip(s["k_mean"] + s["k_sd"] * d["k"], 0, None)  # delivery factor
    def lhr(w, kind):  # event-weighted log HR for one event type
        return k * np.sum(w * dmmol * ctt_beta(kind, s["lag"], s["ctt_table"])[None, :], axis=1)  # sum over follow-up years
    s3 = s["s3_lo"] + (s["s3_hi"] - s["s3_lo"]) * d["s3"]  # MACE-3 share of MACE-4 events
    works = d["null"] >= s["p_null"]  # worlds where the drug has its lipid-based benefit
    dm_bw = BW_BASE_MMOL * s["ldl_year1"] / 100 * worth  # BROADWAY year-1 effective LDL-C lowering, mmol/L
    b1 = {kind: ctt_beta(kind, s["lag"], s["ctt_table"])[0] for kind in ("mce", "rev", "stroke")}  # year-1 log rate ratios
    lhr_bw = k * dm_bw * (s3 * (STROKE_SHARE * b1["stroke"] + (1 - STROKE_SHARE) * b1["mce"]) + (1 - s3) * b1["rev"])  # predicted BROADWAY log HR
    lhr_bw = np.where(works, lhr_bw, 0.0)  # no benefit in null worlds
    wt = np.exp(-0.5 * ((LHR_BW_OBS - lhr_bw) / SE_BW) ** 2) if s["use_broadway"] else np.ones(n)  # weight from BROADWAY's result
    out = {"wt": wt / wt.mean(), "lhr_bw": lhr_bw}  # results; weights scaled to average 1
    r3 = s["r3_mean"] + s["r3_sd"] * d["r3"]  # MACE-3 log ratio of each world (Section 5.6)
    for tag, w in [("int", w_int), ("inc", w_inc), ("fin", w_fin)]:  # interim, added, final events
        hard = STROKE_SHARE * lhr(w, "stroke") + (1 - STROKE_SHARE) * lhr(w, "mce")  # log HR of the hard events (CTT event types)
        l4 = s3 * hard + (1 - s3) * lhr(w, "rev")  # MACE-4 log HR
        l3 = r3 * l4 if s["mace3"] == "ratio" else hard  # MACE-3 log HR: trial-based ratio (main) or CTT event types (v01)
        out[f"lhr3_{tag}"], out[f"lhr4_{tag}"] = np.where(works, l3, 0.0), np.where(works, l4, 0.0)  # no benefit in null worlds
    d3i, d3f = s3 * d4i, s3 * d4f  # MACE-3 events
    rho = np.sqrt(s3) * s["rho_scale"]  # correlation of the two tests (shared-event shortcut; the appendix checks it)
    z4i = -out["lhr4_int"] * np.sqrt(d4i) / 2 + d["e4"]  # interim MACE-4 z
    z3i = -out["lhr3_int"] * np.sqrt(d3i) / 2 + rho * d["e4"] + np.sqrt(1 - rho ** 2) * d["e3"]  # interim MACE-3 z
    t = d4i / d4f  # information fraction
    c4, c3 = interim_z(s["rule4"], t), interim_z(s["rule3"], t)  # interim bars
    stop = (z4i > c4) & (z3i > c3)  # stop for efficacy
    z4inc = -out["lhr4_inc"] * np.sqrt(d4f - d4i) / 2 + d["e4_inc"]  # z of the added events
    z4f = (np.sqrt(d4i) * z4i + np.sqrt(d4f - d4i) * z4inc) / np.sqrt(d4f)  # final MACE-4 z
    z3inc = -out["lhr3_inc"] * np.sqrt(d3f - d3i) / 2 + rho * d["e4_inc"] + np.sqrt(1 - rho ** 2) * d["e3_inc"]  # added MACE-3 z
    z3f = (np.sqrt(d3i) * z3i + np.sqrt(d3f - d3i) * z3inc) / np.sqrt(d3f)  # final MACE-3 z
    zf4 = np.interp(t, T_GRID, FINAL_Z[s["rule4"]])  # final MACE-4 bar
    zf3 = np.interp(t, T_GRID, FINAL_Z[s["rule3"]])  # final MACE-3 bar
    win_final = (~stop) & (z4f > zf4)  # MACE-4 wins at the final after continuing
    out.update(d4i=d4i, d4f=d4f, d3i=d3i, d3f=d3f, t=t, z4i=z4i, z3i=z3i, z4f=z4f, z3f=z3f, stop=stop,
               cross4=z4i > c4, cross3=z3i > c3, win_final=win_final, success=stop | win_final,
               m3_final=win_final & (z3f > zf3), works=works, k=k, date_fin=DATE_GRID.values[i_fin])  # store
    return out  # per-world arrays


def wmean(x, w):
    """Weighted mean of x (a share if x is True/False) with world weights w."""
    return float(np.sum(w * x) / np.sum(w))  # weighted average


def wq(x, w, ps=(2.5, 10, 50, 90, 97.5)):
    """Weighted percentiles of x with world weights w; ps in percent."""
    order = np.argsort(x)  # sort the values
    xs, ws = x[order], w[order]  # sorted values and their weights
    cum = (np.cumsum(ws) - 0.5 * ws) / ws.sum()  # cumulative weight at each value
    return np.interp(np.array(ps) / 100, cum, xs)  # read off the percentiles


W = forecast(BASE)  # the main forecast
WT = W["wt"]  # world weights after BROADWAY's result
ESS = float(WT.sum() ** 2 / np.sum(WT ** 2))  # effective number of worlds after weighting
P_STOP = wmean(W["stop"], WT)  # chance of stopping at the interim
P_SUCCESS = wmean(W["success"], WT)  # chance of a MACE-4 win by the full analysis
P_WIN_IF_CONT = wmean(W["win_final"][~W["stop"]], WT[~W["stop"]])  # chance of a final win among worlds that continue
P_CROSS4, P_CROSS3 = wmean(W["cross4"], WT), wmean(W["cross3"], WT)  # each test alone at the interim
P_WORKS_POST = wmean(W["works"], WT)  # share of worlds where the drug works, after BROADWAY
K_POST = wmean(W["k"], WT)  # mean delivery factor after BROADWAY
MC = lambda p: 1.96 * np.sqrt(p * (1 - p) / ESS)  # Monte Carlo 95% half-width for a probability
print(f"Effective number of worlds after BROADWAY weighting: {ESS:,.0f} of {N_WORLDS:,}")  # print
print(f"After BROADWAY: chance the drug works {P_WORKS_POST:.1%} (before {1 - P_NULL:.0%}); mean k {K_POST:.2f} (before {K_MEAN:.2f})")  # print
check("p_works_post", P_WORKS_POST * 100, 92.2, 0.1)  # quoted in Section 5
check("k_post", K_POST, 0.61, 0.01)  # quoted in Section 5
print(f"Stop at interim: {P_STOP:.1%} (±{MC(P_STOP):.1%} Monte Carlo)")  # print
print(f"MACE-4 crosses: {P_CROSS4:.1%}; MACE-3 crosses: {P_CROSS3:.1%}")  # print
print(f"Win on MACE-4 by the full analysis: {P_SUCCESS:.1%}; win at the final if the trial continues: {P_WIN_IF_CONT:.1%}")  # print
check("p_stop", P_STOP * 100, 11.9, 0.1)  # quoted in Sections 9 and 12 and the opening note
check("p_cross4", P_CROSS4 * 100, 16.0, 0.1)  # quoted in Sections 9 and 12
check("p_cross3", P_CROSS3 * 100, 21.7, 0.1)  # quoted in Sections 9 and 12
check("p_success", P_SUCCESS * 100, 39.3, 0.1)  # quoted in Sections 9 and 12
check("p_win_if_cont", P_WIN_IF_CONT * 100, 31.1, 0.1)  # quoted in Sections 9 and 12

# %%
PCT = ["2.5%", "10%", "median", "90%", "97.5%"]  # column names of the summaries
wk = W["works"]  # worlds where the drug works
HR_TABLE = pd.DataFrame({name: wq(np.exp(W[key]), WT) for name, key in [
    ("MACE-4 true HR, interim", "lhr4_int"), ("MACE-3 true HR, interim", "lhr3_int"),
    ("MACE-4 true HR, final", "lhr4_fin"), ("MACE-3 true HR, final", "lhr3_fin")]}, index=PCT).T  # true-HR summary, all worlds
HR_TABLE_WORKS = pd.DataFrame({name: wq(np.exp(W[key][wk]), WT[wk]) for name, key in [
    ("MACE-4 true HR, interim (drug works)", "lhr4_int"), ("MACE-3 true HR, interim (drug works)", "lhr3_int"),
    ("MACE-4 true HR, final (drug works)", "lhr4_fin"), ("MACE-3 true HR, final (drug works)", "lhr3_fin")]}, index=PCT).T  # same, drug works
display(pd.concat([HR_TABLE, HR_TABLE_WORKS]).round(3))  # show both
EV_TABLE = pd.DataFrame({name: wq(W[key], WT) for name, key in [("MACE-4 events, interim", "d4i"),
    ("MACE-3 events, interim", "d3i"), ("MACE-4 events, final", "d4f")]}, index=PCT).T  # event counts
display(EV_TABLE.round(0))  # show them
HR4_MED = float(HR_TABLE_WORKS.iloc[0]["median"])  # median MACE-4 HR when the drug works
HR3_MED = float(HR_TABLE_WORKS.iloc[1]["median"])  # median MACE-3 HR when the drug works
check("hr4_med", HR4_MED, 0.920, 0.001)  # quoted below
check("hr3_med", HR3_MED, 0.904, 0.001)  # quoted below
check("hr4_p10", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "10%"], 0.879, 0.001)  # quoted below
check("hr3_p10", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "10%"], 0.851, 0.001)  # quoted in Section 12
check("hr3_p90", HR_TABLE_WORKS.loc["MACE-3 true HR, interim (drug works)", "90%"], 0.947, 0.001)  # quoted in Section 12
check("hr4_p90", HR_TABLE_WORKS.loc["MACE-4 true HR, interim (drug works)", "90%"], 0.955, 0.001)  # quoted below
check("d4i_med", float(EV_TABLE.loc["MACE-4 events, interim", "median"]), 1210, 1)  # quoted below

# %% [markdown]
# The first table summarizes the true hazard ratios across worlds (all worlds, then only the 90% where the drug
# works). The second summarizes the event counts. "True" means the effect the trial would show with infinite events.

# %%
fig, ax = plt.subplots()  # one chart
bins = np.arange(0.78, 1.025, 0.005)  # 0.005-wide bins of HR
for key, colour, label, xlab in [("lhr4_int", GOLD, "MACE-4", 0.932), ("lhr3_int", TEXT, "MACE-3", 0.887)]:  # two series
    vals = np.exp(W[key][wk])  # true HR in worlds where the drug works
    hist, edges = np.histogram(vals, bins=bins, weights=WT[wk])  # weighted counts per bin
    share = 100 * hist / WT.sum()  # share of all (weighted) worlds, percent
    ax.step(edges[:-1], share, where="post", color=colour, lw=1.4)  # step line
    ax.text(xlab, share.max() * 0.97, label, color=colour, fontsize=8.5, ha="left" if label == "MACE-4" else "right")  # direct label beside the peak
ax.axvline(b.loc["p01_two_sided", "observed HR needed, MACE-4 (1,200 events)"], color=GOLD, ls="--", lw=0.9)  # MACE-4 bar
ax.text(0.858, 6.0, "MACE-4 bar:\nobserved HR 0.862", color=NOTE, fontsize=7.5, ha="right")  # its label
ax.text(0.998, 5.0, f"No benefit: {1 - P_WORKS_POST:.1%}\nof worlds (not shown)", color=NOTE, fontsize=7.5, ha="right")  # null worlds note
ax.set_xlim(0.78, 1.0)  # x range
ax.set_xlabel("True hazard ratio at the interim (obicetrapib against placebo)")  # x axis
ax.set_ylabel("Share of all worlds per 0.005 bin (%)")  # y axis
show_plot("hr_forecast",
          f"In the worlds where obicetrapib works, the true MACE-4 hazard ratio at the interim centres on {HR4_MED:.2f} "
          f"(80% range {HR_TABLE_WORKS.iloc[0, 1]:.2f}-{HR_TABLE_WORKS.iloc[0, 3]:.2f}), above the 0.862 that the observed "
          "HR must reach. Step lines show the distribution of the true interim hazard ratio across the 200,000 "
          "simulated worlds, weighted by BROADWAY's MACE result, in the worlds where the drug has a lipid-based benefit "
          f"({P_WORKS_POST:.1%} of the weight): gold = MACE-4, black = MACE-3. "
          "The dashed line is the observed MACE-4 HR needed to cross p < 0.01 two-sided with 1,200 events. A true HR "
          "above the bar can still cross by luck. Modelled.",
          "Forecast in Section 9 (inputs from Sections 2 and 5).")  # save and caption

# %%
fig, ax = plt.subplots()  # one chart
cases = [("Stop at the interim", W["stop"]), ("MACE-4 crosses at the interim", W["cross4"]),
         ("MACE-3 crosses at the interim", W["cross3"]), ("Win on MACE-4 by the full analysis", W["success"])]  # outcomes
for y, (label, arr) in zip(range(len(cases))[::-1], cases):  # one bar per outcome
    p = wmean(arr, WT)  # chance (weighted)
    ax.barh(y, 100 * p, color=TEAL if "Win" not in label else GOLD, height=0.55)  # bar
    ax.errorbar(100 * p, y, xerr=100 * MC(p), color=TEXT, capsize=3, lw=0.9)  # Monte Carlo 95% range
    ax.text(100 * p + 2, y, f"{p:.1%}", va="center", fontsize=8.5)  # value label
    ax.text(-1, y, label, va="center", ha="right", fontsize=8.5)  # outcome label
ax.set_yticks([])  # no y ticks
ax.set_xlim(0, 100)  # x range
ax.set_xlabel("Chance across 200,000 simulated worlds (%)")  # x axis
show_plot("chances",
          f"The main forecast gives a {P_STOP:.0%} chance of a stop at the interim and a {P_SUCCESS:.0%} chance of a MACE-4 "
          "win by the full analysis. Bars show the share of 200,000 simulated worlds with each outcome (teal = interim "
          "outcomes, gold = win by the full analysis). Black whiskers are Monte Carlo 95% ranges (±0.1 to ±0.2 points; the "
          "uncertainty from the assumptions is larger and is shown in Section 11). Modelled.",
          "Forecast in Section 9.")  # save and caption

# %% [markdown]
# **The expected Kaplan-Meier curves.** Figure 3 shows the expected curves for a typical world (the median of every
# input) at the interim, with the numbers at risk. It is an expected path, not a draw.

# %%
med_lam2 = LAM2_GRID[j_mid]  # typical later rate
med_pct = np.r_[LDL_YEAR1, (L_LATE_LO + L_LATE_HI) / 2 * (1 - (ATT_LO + ATT_HI) / 2) ** np.arange(0, 5)]  # typical LDL-C fall by year
med_dm = BASE_LDL_MMOL * med_pct / 100 * WORTH_MEAN  # typical effective lowering, mmol/L
s3_med = (S3_LO + S3_HI) / 2  # typical MACE-3 share
hard_beta = STROKE_SHARE * ctt_beta("stroke") + (1 - STROKE_SHARE) * ctt_beta("mce")  # hard events, log RR per mmol/L by year
lhr4_year = K_MEAN * med_dm * (s3_med * hard_beta + (1 - s3_med) * ctt_beta("rev"))  # MACE-4 log HR by year
tt = np.linspace(0, 4.75, 300)  # follow-up times, years
yr = np.minimum(tt.astype(int), 5)  # follow-up year of each time
haz_p = np.where(tt < 1, LAMBDA1, med_lam2) / (1 + np.exp(lhr4_year[yr])) * 2  # placebo hazard so that the pooled rate matches the blinded rate
haz_t = haz_p * np.exp(lhr4_year[yr])  # obicetrapib hazard
dt = tt[1] - tt[0]  # time step
cum_p = 1 - np.exp(-np.cumsum(haz_p) * dt)  # placebo cumulative incidence
cum_t = 1 - np.exp(-np.cumsum(haz_t) * dt)  # obicetrapib cumulative incidence
fig, ax = plt.subplots()  # one chart
ax.plot(tt, 100 * cum_p, color=PLUM, lw=1.6)  # placebo curve
ax.plot(tt, 100 * cum_t, color=TEAL, lw=1.6)  # obicetrapib curve
ax.text(4.8, 100 * cum_p[-1], "Placebo", color=PLUM, va="center", fontsize=8.5)  # label
ax.text(4.8, 100 * cum_t[-1] - 0.4, "Obicetrapib", color=TEAL, va="center", fontsize=8.5)  # label
fu_dec = ((pd.Timestamp("2026-12-01") - ENROL_MONTHS) / pd.Timedelta(days=365.25)).values  # follow-up of each group at the interim
for tk in range(5):  # numbers at risk at whole years
    reach = COHORT_SIZE * np.sum(fu_dec >= tk) / 2  # patients per arm followed at least tk years
    for row, (cum, colour) in enumerate([(cum_p, PLUM), (cum_t, TEAL)]):  # one row per arm
        surv = 1 - np.interp(tk, tt, cum)  # event-free share at tk
        alive = np.exp(-MU_LOSS * tk)  # share not lost to other causes
        ax.text(tk, -2.6 - 1.1 * row, f"{reach * surv * alive:,.0f}", color=colour, ha="center", fontsize=7.5)  # number at risk
ax.text(-0.3, -2.6, "At risk:", color=NOTE, ha="right", fontsize=7.5)  # label
ax.set_xlim(-0.9, 5.6)  # x range, room for the at-risk label
ax.set_ylim(-5, 18)  # y range
ax.set_yticks([0, 5, 10, 15])  # y ticks
ax.axhline(0, color=TEXT, lw=0.6)  # base line
ax.set_xlabel("Years since randomization")  # x axis
ax.set_ylabel("Expected patients with a first MACE-4 event (%)")  # y axis
show_plot("expected_km",
          f"In a typical world the curves barely separate in year 1 and then diverge slowly (MACE-4 HR about "
          f"{np.exp(lhr4_year[0]):.2f} in year 1 and {np.exp(lhr4_year[2]):.2f} in year 3). Expected cumulative incidence "
          "of a first MACE-4 event, placebo (plum) and obicetrapib (teal), with every input at its middle value; the "
          "pooled rate matches the blinded 4.5 per 100 patient-years in year 1 and 3.6 later. Numbers under the axis are "
          "expected patients at risk per arm at the interim (1 December 2026), from even enrolment, the event rate and "
          "other exits. An expected path, not a random draw. Modelled.",
          "Model in Sections 2, 5 and 9.")  # save and caption

# %% [markdown]
# **What it shows.** The main forecast gives a **12% chance of a stop at the interim** (11.9% across 200,000 worlds;
# Monte Carlo range ±0.2 points) and a **39% chance of a MACE-4 win by the full analysis** (39.3%). If the trial
# continues, the chance of a final win is 31% (31.1%). At the interim, MACE-4 alone crosses in 16.0% of worlds and MACE-3
# alone in 21.7%; MACE-4 is the harder test. In the worlds where the drug works, the true MACE-4 HR at the interim
# has a median of 0.920 and an 80% range of 0.879 to 0.955 (modelled range of plausible values); MACE-3's median is
# 0.904 (80% range 0.851 to 0.947). The median interim count is 1,210 MACE-4 events, above the ">950" the company gave
# for the interim (Investor Day slide 88) in every simulated world. The company extended PREVAIL to have power for a
# 15% MACE-4 reduction (HR 0.85, same slide); the model's typical true HR is weaker than that. The forecast is modest because the
# median true MACE-4 HR sits well above the observed HR of 0.862 that MACE-4 needs. A stop needs a strong drug and a
# lucky draw.
#
# **What would change this view.** Most of all the delivery factor k and the lipid worth (Section 11).
#
# **What Section 9 showed.** Across 200,000 simulated worlds, PREVAIL stops for efficacy at the interim in about 12%
# and wins on MACE-4 by the full analysis in about 39%. If it continues, the chance of a final win falls to about 31%.
# The typical true MACE-4 HR is about 0.92 at the interim, above the 0.86 that the observed HR must reach.

# %% [markdown]
# ### What step 12 passes on
#
# The values below go to `outputs/step12.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("p_stop_interim", P_STOP, "probability", "modelled", "Step 12"),
 ("p_win_by_full_analysis", P_SUCCESS, "probability", "modelled", "Step 12"),
 ("p_win_at_final_if_continued", P_WIN_IF_CONT, "probability", "modelled", "Step 12"),
 ("p_mace4_cross_interim", P_CROSS4, "probability", "modelled", "Step 12"),
 ("p_mace3_cross_interim", P_CROSS3, "probability", "modelled", "Step 12"),
 ("true_hr4_interim_median_drug_works", HR4_MED, "hazard ratio", "modelled", "Step 12"),
 ("mace3_share_of_mace4", [S3_LO, S3_HI], "share", "assumed from Step 10", "Step 12"),
 ("stroke_share_of_mace3", STROKE_SHARE, "share", "observed (REVEAL placebo)", "REVEAL NEJM 2017, Figure 2"),
 ("p_no_benefit", P_NULL, "probability", "assumed", "Step 12")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 12 showed.** Across 200,000 simulated worlds, PREVAIL stops for efficacy at the interim in about 12% and wins on MACE-4 by the full analysis in about 39%.
