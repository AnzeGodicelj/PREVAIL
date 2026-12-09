# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PREVAIL step 19: The assumptions of the forecast: what they are and where they come from
#
# **Version v07, 9 December 2026; forecast frozen on 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data were public on the freeze date.
# The forecast uses the base case (step 00). The measured-inputs scenario of v03 is one alternative scenario (step 14).
#
# **What this step solves.** One place that lists every assumption of the forecast: what it is, its value, where the
# value comes from, what kind of statement it is, what it feeds, and what happens to the answer if it is wrong. It
# changes no forecast number. This step is also issued as a report of its own.

# %% [markdown]
# ### Before you start
#
# **The idea in plain words.** A forecast is a chain of statements. Some were measured in a trial. Some were said by
# the company. Some are choices made for this model. The answer (68.9% chance of an early stop) is only as good as
# the weakest link that matters. This step lays the chain out link by link.
#
# **Words used here.**
#
# - **Empirical input:** a number measured in a trial or a pooled analysis and printed in a paper.
# - **Sponsor statement:** a number the company gave in a slide, a press release or a meeting. It may be right, but
#   nobody outside can check it. A **sponsor decision** is a rule the company and its committees set (how many events,
#   which bar).
# - **Model judgment:** a choice made for this forecast where the evidence does not fix the number.
# - **Computed:** follows by arithmetic from other rows.
# - **Method:** a statistical result used as a tool.
# - **Alternative:** the value the measured-inputs scenario uses instead (step 14).
#
# **How to read the tables.** Every value is read from the ledger (`outputs/inputs_ledger.csv`), the file that the
# steps write and read. Nothing is typed twice. The column "if the alternative is used" gives the stop chance when
# only that one assumption is changed (step 14); the base case gives 68.9%.
#
# **Python used here** (step 00, Section 3): tables and a loop. Nothing new.
#
# **The setup cell.** The next cell is the same in every step: it loads the tools and the chart style, and reads the ledger. `VALUE["name"]` then gives a number that an earlier step found. Step 00, Section 3.9 explains each line.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
import io  # lets pandas read a table typed in as text
import json  # read and write the ledger values
import numpy as np  # whole-array arithmetic
import pandas as pd  # tables
from scipy import stats  # the Normal curve
import matplotlib.pyplot as plt  # charts
from matplotlib import font_manager  # load the report font
from IPython.display import display, Image  # show tables and source screenshots

THIS_STEP = "19"  # this step's number
CHECK = True  # True: stop if a number quoted in the text moves; False: skip the checks and explore
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
for font_file in Path("fonts").glob("*.ttf"):  # every font file shipped in fonts/
    font_manager.fontManager.addfont(str(font_file))  # register it
plt.style.use("prevail.mplstyle")  # the chart style shared by every step
PLUM, TEAL, GOLD, GREY, INK, NOTE = "#442142", "#3F8373", "#B4A87D", "#C9C9C9", "#000000", "#585858"  # placebo; obicetrapib (arm and own trials); the base case; light grey; text; notes and the measured-inputs scenario
LEDGER = pd.read_csv("outputs/inputs_ledger.csv", dtype=str)  # every input saved by earlier steps
VALUE = dict(zip(LEDGER.name, LEDGER.value.map(json.loads)))  # input name -> value
W = np.load("outputs/worlds_base_case.npz")  # the base case's 200,000 worlds (step 11)
D4I, D3I, D4F = VALUE["d4_interim"], VALUE["d3_interim"], VALUE["d4_final"]  # event counts (step 01)
C4, C3, CF = VALUE["z4_interim_bar"], VALUE["z3_interim_bar"], VALUE["z_final_bar"]  # the three bars (step 10)
print(f"Ledger: {len(LEDGER)} rows; worlds: {len(W['stop']):,}; stop chance {W['stop'].mean():.1%}")  # confirm

# %% [markdown]
# ## Step 19. The assumptions of the forecast
#
# **The question.** What does the forecast assume, where does each assumption come from, and which ones carry the
# answer?
#
# **What we do.** Section 1 walks the chain from LDL-C to the chance of a stop with its numbers. Sections 2 to 8 take
# the assumptions family by family. Section 9 lists the assumptions that are not a number. Section 10 ranks them.
#
# ## Section 1. The chain, in one table
#
# **The question.** How does the forecast get from "obicetrapib lowers LDL-C" to "68.9% chance of an early stop"?
#
# **Toy example: the first two links.** PREVAIL's patients start at 103 mg/dL. A fall of 36.5% is 37.6 mg/dL, and
# 37.6 / 38.67 = 0.97 mmol/L. The statin trials found a rate ratio of 0.78 per mmol/L. For 0.97 mmol/L the short
# rule gives 0.78 raised to the power 0.97 = 0.785.

# %%
LDL0 = VALUE["baseline_ldl_mgdl"]  # baseline LDL-C, mg/dL (step 04)
FALL = VALUE["ldl_fall_pct_by_half_year"][0]  # LDL-C fall against placebo, % (step 04)
MMOL = LDL0 * FALL / 100 / VALUE["mgdl_per_mmol"]  # the fall in mmol/L
SHORT_RULE = 0.78 ** MMOL  # hazard ratio if the summary statin rule applied in full from day 0 (CTT 2010: 0.78 per mmol/L)
OAT_STOP = VALUE["one_at_a_time_stop_pct"]  # stop chance with one assumption changed (step 14)
BASE_STOP = 100 * VALUE["p_stop_interim"]  # the base case's stop chance, % (step 11)
print(f"Toy: {LDL0} x {FALL}% = {LDL0 * FALL / 100:.1f} mg/dL = {MMOL:.2f} mmol/L; 0.78 ** {MMOL:.2f} = {SHORT_RULE:.3f}")  # the toy line
CHAIN = pd.DataFrame([
    ("1", "Baseline LDL-C", f"{LDL0} mg/dL", "sponsor statement", "04"),
    ("2", "LDL-C fall against placebo, held for the whole trial", f"{FALL}% = {MMOL:.2f} mmol/L", "sponsor statement, via a broker note", "04"),
    ("3", "Worth of that fall next to a statin's (lipid worth)", f"{VALUE['lipid_worth'][0]:.1f}", "model judgment", "05"),
    ("4", "Statin rule: fewer events per mmol/L, by kind of event and by year", "about 0.78 per mmol/L overall", "empirical (CTT), via a broker note", "06"),
    ("5", "No benefit in the first six months", "months 0-6", "sponsor statement, via broker notes", "06"),
    ("6", "Which events make up MACE-4, and when they happen", "five kinds; shares by half-year", "model judgment", "03, 06"),
    ("7", "True MACE-4 hazard ratio at the interim if obicetrapib delivers the full statin benefit (k = 1)", f"{VALUE['hr4_interim_at_k1']:.3f}", "computed from rows 1-6", "06"),
    ("8", "Share of the statin benefit delivered (k)", f"mean {VALUE['k'][0]:.1f}, SD {VALUE['k'][1]:.2f}", "model judgment", "07"),
    ("9", "Chance that obicetrapib does nothing for MACE", f"{VALUE['p_no_benefit']:.0%}", "model judgment", "08"),
    ("10", "MACE-3 hazard ratio", f"MACE-4 hazard ratio minus {VALUE['mace3_gap'][0]} to {VALUE['mace3_gap'][1]}", "model judgment, via a broker note", "09"),
    ("11", "Events at the interim: MACE-4 and MACE-3", f"{VALUE['d4_interim']:,} and {VALUE['d3_interim']}", "sponsor statement; model judgment", "01"),
    ("12", "Trial result = true effect + chance: Z = -ln(HR) x sqrt(events) / 2 + Normal noise", f"correlation of the two Z values {VALUE['corr_mace4_mace3']}", "method", "02, 10"),
    ("13", "Bars to cross at the interim", f"Z above {VALUE['z4_interim_bar']:.3f} (MACE-4) and {VALUE['z3_interim_bar']:.3f} (MACE-3)", "sponsor statements", "10"),
    ("14", "Observed MACE-4 hazard ratio needed", f"{VALUE['hr_needed']['mace4_interim']:.3f} or lower", "computed from rows 11-13", "10"),
    ("15", "Chance of a stop for efficacy at the interim", f"{VALUE['p_stop_interim']:.1%}", "computed: 200,000 simulated worlds", "11"),
], columns=["link", "what", "value", "kind of statement", "step"])  # the chain, each value read from the ledger
with pd.option_context("display.max_colwidth", None):  # show the full texts
    display(CHAIN)  # the chain table
if CHECK:  # stop if a quoted number moves
    assert abs(MMOL - VALUE["ldl_fall_mmol"]) < 0.0005 and abs(MMOL - 0.97) < 0.005 and abs(LDL0 * FALL / 100 - 37.6) < 0.05, MMOL  # 37.6 mg/dL = 0.97 mmol/L
    assert abs(SHORT_RULE - 0.785) < 0.0005 and abs(VALUE["hr4_interim_at_k1"] - 0.80) < 0.001, SHORT_RULE  # 0.785 and 0.80
    assert abs(BASE_STOP - 68.9) < 0.06 and abs(VALUE["hr_needed"]["mace4_interim"] - 0.862) < 0.0005  # 68.9% and 0.862

# %% [markdown]
# **What it shows.** The chain has 15 links. The true hazard ratio in the centre of the base case is 0.80 (link 7). It
# is a little weaker than the short rule's 0.785 because the model gives no benefit in the first six months and uses
# the weaker first-year statin values. The trial needs to observe 0.862 or lower (link 14). The distance between 0.80
# and 0.862 is what chance, k and the no-benefit worlds eat into.
#
# **What Section 1 showed.** The forecast is one chain: LDL-C fall, statin rule, k, event counts, bars. Links 2, 3
# and 8 are judgments or unchecked statements, and Section 10 shows they carry the answer.

# %%
REGISTER = pd.read_csv(io.StringIO("""name|family|what|kind|feeds|alt_key|support
n_patients|2 The trial and its analyses|Patients randomized|sponsor statement|event timing (step 01)||not in doubt
d4_interim|2 The trial and its analyses|MACE-4 events at the interim analysis|sponsor decision, reported in a meeting|precision of the interim test|Event counts|company said "more than 950"; 1,200 is a moderator's arithmetic
d4_final|2 The trial and its analyses|MACE-4 events at the final analysis|sponsor decision, reported in a meeting|precision of the final test; the final bar|Event counts|company said 25-30% more than the interim
d3_interim|2 The trial and its analyses|MACE-3 events at the interim analysis|model judgment|precision of the MACE-3 test||no company number; 53% of MACE-4, BROADWAY had 55%
z4_interim_bar|2 The trial and its analyses|Bar for MACE-4 at the interim (two-sided p below 0.01)|sponsor decision, reported in a meeting|stop rule|MACE-3 bar|company statement; that it is two-sided is assumed
z3_interim_bar|2 The trial and its analyses|Bar for MACE-3 at the interim (two-sided p below 0.025)|sponsor decision, from meeting notes|stop rule|MACE-3 bar|one set of notes; the company said only "lower than MACE-4's"
z_final_bar|2 The trial and its analyses|Bar for MACE-4 at the final analysis|computed|win by the full analysis||assumes 2.5% one-sided in total over two looks
corr_mace4_mace3|2 The trial and its analyses|Correlation between the MACE-4 and MACE-3 results|computed|stop rule (both must cross)|MACE-3 bar|follows from the event counts
lambda1_per_py|3 Event rate and calendar|MACE-4 events per patient per year in year 1, both arms|sponsor statement, read off a chart|date of the interim only||blinded data
lambda2_per_py|3 Event rate and calendar|MACE-4 events per patient per year after year 1: low, middle, high|model judgment|date of the interim only||company said "lower than expected", no number
other_exit_per_py|3 Event rate and calendar|Share of patients leaving the trial each year for other reasons|model judgment|date of the interim only||no source
enrolment_months|3 Event rate and calendar|First and last month of enrolment|sponsor statement|date of the interim only||not in doubt
event_types|4 Which events are counted|The five kinds of event in MACE-4|model judgment|weights of the statin rule (step 06)||endpoint wording differs between company documents
mix_year1|4 Which events are counted|Share of each kind of event in year 1|model judgment|weights of the statin rule (step 06)||no PREVAIL data; set in the 3 December model
mix_later|4 Which events are counted|Share of each kind of event after year 1|model judgment|weights of the statin rule (step 06)||no PREVAIL data; set in the 3 December model
added_events_elective|4 Which events are counted|Extra events when elective revascularization is counted, as a share|computed from FOURIER|check of the event counts (step 03)||one trial
baseline_ldl_mgdl|5 LDL-C lowering|Baseline LDL-C|sponsor statement|size of the LDL-C fall in mmol/L||blinded mean, both arms
ldl_fall_pct_by_half_year|5 LDL-C lowering|LDL-C fall against placebo in each half-year|sponsor statement, via a broker note|size of the LDL-C fall in mmol/L|LDL-C fades|weak: BROADWAY measured 24% at one year in everyone randomized (step 04)
ldl_fall_mmol|5 LDL-C lowering|The fall in mmol/L|computed|true hazard ratio||follows from the two rows above
lipid_worth|5 LDL-C lowering|Worth of a mmol/L lowered by obicetrapib next to one lowered by a statin: mean and SD|model judgment|true hazard ratio|Lipid worth|moderate: apoB fell 0.57 times as much as LDL-C (step 05)
rr_by_type|6 From LDL-C to the hazard ratio|Rate ratio per mmol/L for each kind of event, year 1 and later|empirical (CTT), via a broker note; split by kind is a judgment|true hazard ratio|Effect built as in v03|statin trials; year-by-year values checked against the CTT appendix (step 06)
no_benefit_half_years|6 From LDL-C to the hazard ratio|Half-years with no benefit at all (1 = months 0-6)|sponsor statement, via broker notes|true hazard ratio|Effect built as in v03|company's landmark analysis of BROADWAY; cautious choice
share_interim_by_half_year|6 From LDL-C to the hazard ratio|Share of the interim's events that fall in each half-year of follow-up|model judgment|true hazard ratio at the interim||checked against the event model of step 01
share_final_by_half_year|6 From LDL-C to the hazard ratio|Share of the final analysis's events in each half-year of follow-up|model judgment|true hazard ratio at the final||set in the 3 December model
k|6 From LDL-C to the hazard ratio|Share of the statin benefit that obicetrapib delivers: mean and SD|model judgment|true hazard ratio|Benefit per mmol/L|weak: five add-on trials average 0.59 (steps 07, 16, 18)
p_no_benefit|6 From LDL-C to the hazard ratio|Chance that obicetrapib does nothing for MACE|model judgment|10% of worlds have a hazard ratio of 1||class record: one CETP inhibitor of four reduced events
use_broadway_weight|6 From LDL-C to the hazard ratio|Whether BROADWAY's own 114 events adjust the worlds|model judgment|weights of the worlds|BROADWAY's MACE|leaving it out is the cautious choice
mace3_gap|7 MACE-3|MACE-4 hazard ratio minus MACE-3 hazard ratio, drawn evenly between two values|model judgment, via a broker note|MACE-3 test|MACE-3 from|six trials showed a gap of 0.00 to 0.06 (step 09)
mace3_hr_floor|7 MACE-3|Lowest MACE-3 hazard ratio allowed|model judgment|guard against impossible values||rarely reached
z_shortcut|8 Statistics and simulation|Formula that turns a true hazard ratio and an event count into a trial result|method|every test||standard result; checked by simulation in step 02
n_worlds|8 Statistics and simulation|Simulated worlds|setting|precision of the 68.9%||simulation error about 0.1 point
seed|8 Statistics and simulation|Starting number of the random-number generator|setting|reproducibility||another seed moves the answer by about 0.1 point
"""), sep="|", dtype=str).fillna("")  # one row per assumption; the value, unit and source are read from the ledger below
LED = LEDGER.drop_duplicates("name").set_index("name")  # ledger rows by name


def short(value):  # a ledger value as short text
    if isinstance(value, list) and len(value) > 6:  # a long list
        return f"{value[0]} ... {value[-1]} ({len(value)} values)"  # first and last
    if isinstance(value, dict):  # a table inside the ledger
        return "; ".join(f"{k}: {v}" for k, v in list(value.items())[:2])[:90] + (" ..." if len(value) > 2 else "")  # first two entries
    return str(value)  # numbers, text and short lists as they are


def effect(alt_key):  # stop chance when only this assumption takes its alternative value
    if not alt_key:  # no one-at-a-time run for this row
        return ""  # leave the cell empty
    label = next(k for k in OAT_STOP if k.startswith(alt_key))  # the matching scenario of step 14
    return f"{OAT_STOP[label]:.1f}% ({OAT_STOP[label] - BASE_STOP:+.1f} points)"  # the stop chance and its change


REGISTER["value"] = [short(VALUE[n]) for n in REGISTER.name]  # value, from the ledger
REGISTER["unit"] = [LED.unit[n] for n in REGISTER.name]  # unit or meaning, from the ledger
REGISTER["source"] = [LED.source[n] for n in REGISTER.name]  # source, from the ledger
REGISTER["step"] = [LED.step[n] for n in REGISTER.name]  # the step that sets it
REGISTER["alternative"] = [short(json.loads(LED.alternative[n])) for n in REGISTER.name]  # value in the measured-inputs scenario
REGISTER["if the alternative is used"] = [effect(a) for a in REGISTER.alt_key]  # effect on the stop chance (step 14)
REGISTER.drop(columns=["alt_key"]).to_csv("outputs/table_assumption_register.csv", index=False)  # the whole register, for the reader


def show_family(number):  # show one family of assumptions as a table
    part = REGISTER[REGISTER.family.str.startswith(str(number))]  # its rows
    with pd.option_context("display.max_colwidth", None):  # show the full texts
        display(part[["what", "value", "kind", "source", "feeds", "alternative", "if the alternative is used", "support"]].rename(columns={"what": "assumption", "kind": "kind of statement", "source": "where it comes from", "feeds": "what it feeds", "alternative": "alternative value", "support": "how well supported"}).reset_index(drop=True))  # the table


print(f"{len(REGISTER)} assumptions in {REGISTER.family.nunique()} families; all {REGISTER.name.isin(LEDGER.name).sum()} are in the ledger")  # confirm
if CHECK:  # stop if the register and the ledger disagree
    assert REGISTER.name.isin(LEDGER.name).all() and REGISTER.name.is_unique and len(REGISTER) == 32, len(REGISTER)  # every row exists once

# %% [markdown]
# ## Section 2. The trial and its analyses
#
# **The question.** What does the forecast take as given about PREVAIL itself: how many events, which bars?
#
# **Why it matters.** These are the rules of the game. The company and its committees set them; the forecast only
# reads them. Some were heard in meetings and are not in any filing.

# %%
show_family(2)  # the trial and its analyses

# %% [markdown]
# **Where they come from.** The patient count is from a company slide. The interim count of 1,200 is not a company
# number: the company said "more than 950", and 1,200 is the arithmetic of a meeting moderator that the company did
# not correct (step 01). The final count follows from the company's "25-30% more events". The MACE-4 bar (p below 0.01)
# is a company statement; that it is two-sided is an assumption. The MACE-3 bar comes from one set of meeting notes.
# The final bar is computed here so that the two looks together keep a 2.5% one-sided false-win rate (step 10).
#
# **What if they are wrong.** Drawing the counts from a range instead of fixing them moves the stop chance by about
# 1 point. Using the other set of bars moves it by less than 1 point. A different interim count matters more for the
# date than for the chance.
#
# **What Section 2 showed.** The design inputs are sponsor decisions known second-hand. The answer is not sensitive
# to them within the ranges heard.

# %% [markdown]
# ## Section 3. Event rate and calendar
#
# **The question.** What does the forecast assume about how fast events arrive?
#
# **Why it matters.** Less than one might think. PREVAIL's analyses happen at a count of events, not on a date. The
# event rate decides when the interim comes. It does not enter the chance of a stop.

# %%
show_family(3)  # event rate and calendar

# %% [markdown]
# **Where they come from.** The year-1 rate of 4.5 events per 100 patients per year was read off a company chart of
# blinded data (both arms together). For later years the company said only that the rate is "lower than expected", so
# the model uses a low, a middle and a high case. The yearly exit rate of 2% is a model choice with no source.
#
# **What else sets the rate.** Step 18 compares eight trials: the placebo rate follows the kind of patient (recent
# heart attack or stable disease, diabetes) and the events counted. A wide endpoint counted 1.4 to 2.05 times as
# many patients as a hard one in the same trial.
#
# **What if they are wrong.** The interim moves in the calendar. The stop chance stays the same, because 1,200
# events carry the same information whenever they arrive. One caution: if events arrive much later, more of them
# fall in late follow-up, where the statin rule gives more benefit. The model's shares by half-year (Section 6)
# do not move with the rate.
#
# **What Section 3 showed.** The event-rate assumptions are the least certain numbers in the model and matter the
# least for the result: they set the date.

# %% [markdown]
# ## Section 4. Which events are counted
#
# **The question.** What mix of events does the forecast assume inside MACE-4?
#
# **Why it matters.** The statin rule is not the same for every kind of event: LDL-C lowering prevents heart attacks
# and revascularizations more than it prevents strokes or coronary deaths. The mix sets the weights.

# %%
show_family(4)  # which events are counted

# %% [markdown]
# **Where they come from.** The five kinds of event and their shares were set in the 3 December model. PREVAIL has
# published no event mix. BROADWAY and FOURIER give a rough check (step 03).
#
# **What if they are wrong.** A mix with more revascularizations and heart attacks gives a slightly better hazard
# ratio; one with more strokes and deaths a slightly worse one. Step 14 rebuilds the effect the way v03 did (statin
# values by year, benefit from day 0) and the stop chance moves by 5 points.
#
# **What Section 4 showed.** The event mix is a model judgment with no PREVAIL data behind it. Its effect on the
# answer is small.

# %% [markdown]
# ## Section 5. LDL-C lowering
#
# **The question.** How much LDL-C lowering does the forecast assume, and is a mmol/L from obicetrapib worth a mmol/L
# from a statin?
#
# **Why it matters.** Everything downstream is in proportion to this. These rows are the second and third most
# important in the model.

# %%
show_family(5)  # LDL-C lowering

# %% [markdown]
# **Where they come from.** The baseline of 103 mg/dL is a company slide. The 36.5% fall is the centre of the
# company's "35-40%", taken from a broker note of 18 May 2026 and a company slide, and held flat for the whole trial.
# The lipid worth of 1.0 is a judgment: it says a mmol/L of LDL-C is worth the same whichever drug lowers it.
#
# **The evidence against.** BROADWAY measured a fall of 24% at one year in everyone randomized. On-treatment patients
# kept 35%; 11% had stopped the drug. A flat 36.5% needs at least 91% of patients on the drug for the whole trial
# (step 04). For the worth: obicetrapib lowered apoB only 0.57 times as much as LDL-C, and genetic studies of this
# drug class follow apoB (step 05).
#
# **What if they are wrong.** With BROADWAY's fade the stop chance is 38.7%. With an apoB-centred worth it is 48.5%.
#
# **What Section 5 showed.** The LDL-C path is a company statement that the company's own phase 3 trial does not fully
# support. The lipid worth is a judgment with evidence on both sides.

# %% [markdown]
# ## Section 6. From LDL-C to the hazard ratio
#
# **The question.** How does the forecast turn mmol/L into a hazard ratio? You named this one first, and it is the
# heart of the model.
#
# **Why it matters.** The trial tests a hazard ratio. Nobody has measured obicetrapib's. The forecast builds it from
# other drugs' trials, and k says how much of their benefit to expect.
#
# **How the hazard ratio is built.** For each kind of event and each half-year of follow-up, the model takes the
# statin rate ratio per mmol/L, raises it to the power (mmol/L lowered × lipid worth × k), and averages over the events
# of the analysis. The first half-year gets no benefit. With k = 1 the result is 0.80 at the interim.

# %%
show_family(6)  # from LDL-C to the hazard ratio

# %% [markdown]
# **Where they come from.**
#
# - **The statin rule** is empirical: the CTT pooled analysis of 26 statin trials (Lancet 2010). The year-by-year
#   values reached this model through a broker note and were checked against the CTT web appendix (step 06). The split
#   by kind of event is partly a judgment.
# - **No benefit in months 0-6** follows the company's analysis of BROADWAY, where the curves parted after six months.
# - **k = 1.0** is a judgment: obicetrapib delivers the statin benefit in full. Its spread (SD 0.25) is from the
#   3 December model.
# - **10% no-benefit worlds** is a judgment about the drug class, where three of four earlier CETP inhibitors failed.
#
# **The evidence against k = 1.0.** Five outcome trials of drugs added to statins delivered 0.51 to 1.01 of the
# statin benefit, 0.59 on average (step 07). A Bayesian reading of those five gives a new drug about 1 chance in 30
# of 1.0 or more (step 16). The trial populations do not explain the shortfall, and the population closest to
# PREVAIL's among the large trials delivered 0.61 (step 18). REVEAL, the one CETP inhibitor that worked, gives 0.66.
# On the other side: BROADWAY's own 114 events imply a k above 1, with a very wide interval.
#
# **What if they are wrong.** With k centred on 0.59 the stop chance is 30.7%. This is the largest single effect in
# the model. Using the statin rule from day 0, without the six-month delay, raises it to 73.9%.
#
# **What Section 6 showed.** The hazard ratio rests on a strong empirical rule (statins) and one decisive judgment
# (k = 1.0) that the evidence held in this project does not favour.

# %% [markdown]
# ## Section 7. MACE-3
#
# **The question.** What does the forecast assume about the second endpoint, which must also cross its bar?

# %%
show_family(7)  # MACE-3

# %% [markdown]
# **Where it comes from.** The rule "MACE-3 hazard ratio = MACE-4 hazard ratio minus 0.01 to 0.07" is a working rule
# of 2 December from a broker note. Six outcome trials showed a gap of 0.00 to 0.06 (step 09), so the rule is a
# little generous at its top end.
#
# **What if it is wrong.** Using the six-trial ratio instead moves the stop chance to 67.4%.
#
# **What Section 7 showed.** The MACE-3 rule is a judgment close to what trials showed, and the answer is not
# sensitive to it.

# %% [markdown]
# ## Section 8. Statistics and simulation

# %%
show_family(8)  # statistics and simulation

# %% [markdown]
# **Where they come from.** The formula is a standard result for the log-rank test with equal arms; step 02 builds it
# from four patients and checks it by simulation. The number of worlds and the seed are settings.
#
# **What Section 8 showed.** The statistical machinery is standard and checked. It is not where the forecast can go
# wrong.

# %% [markdown]
# ## Section 9. Assumptions that are not a number
#
# **The question.** What does the model take for granted in its structure?
#
# | Assumption | Why the model makes it | What if it is wrong |
# |---|---|---|
# | The benefit comes through LDL-C only. No credit for the fall in Lp(a) or the rise in HDL-C | The statin rule is written in LDL-C; no outcome trial has shown a benefit from HDL-C raising | If Lp(a) lowering adds benefit, the forecast is too low |
# | Obicetrapib does no harm to MACE | BROADWAY showed no blood-pressure rise | An off-target harm would make the forecast too high; the 10% no-benefit worlds cover "no effect", not harm |
# | The LDL-C fall is the same for every patient and constant over the trial | No patient-level data | Patients who stop the drug lower the average fall (Section 5) |
# | The hazard ratio is the same in every kind of patient | Statin trials found this (CTT); step 17 tests diabetes | If diabetes gives a better hazard ratio, the stop chance rises by up to 9 points (step 17) |
# | k, the lipid worth and the no-benefit draw are independent | No evidence of a link | If a low worth and a low k go together, bad worlds are more common |
# | The committee stops the trial if and only if both bars are crossed | The stated rule | A committee may wait for more data, or weigh safety; the chance of an announced stop would be lower |
# | No stop for futility at the interim | No futility rule is public | With a rule like dal-OUTCOMES', 10.3% of worlds stop for futility (step 13) |
# | The interim happens at exactly 1,200 events and the final at 1,530 | Fixed counts keep the model simple | Drawn counts move the stop chance by about 1 point (step 14) |
# | Each patient counts once (first event), arms are equal, and censoring is unrelated to treatment | Standard for a log-rank test | Small |
# | The interim's observed hazard ratio is unbiased for the true one | Standard | After a stop, the reported hazard ratio overstates the benefit slightly (step 16) |
#
# **What Section 9 showed.** The structure leans both ways. Leaving out Lp(a) and the BROADWAY result is cautious;
# assuming a flat LDL-C fall and a committee that follows the rule exactly is generous.

# %% [markdown]
# ## Section 10. Which assumptions carry the answer
#
# **The question.** Of all these, which ones would change the 68.9% most if they were wrong?
#
# **What we do.** We count the assumptions by kind, and chart the stop chance when one assumption at a time takes
# its alternative value (step 14).
#
# **Toy example.** If the base case gives 68.9% and one changed assumption gives 30.7%, that assumption is worth
# 68.9 − 30.7 = about 38 points.

# %%
REGISTER["class"] = REGISTER.kind.str.extract(r"^(empirical|sponsor|model judgment|computed|method|setting)")[0].replace({"sponsor": "sponsor statement or decision"})  # the leading word of each kind
COUNTS = REGISTER["class"].value_counts().rename_axis("kind of statement").reset_index(name="assumptions")  # how many of each kind
display(COUNTS)  # the count table
MOVE = pd.DataFrame([(k, v, v - BASE_STOP) for k, v in OAT_STOP.items() if not k.startswith("None")], columns=["assumption changed", "stop (%)", "points"]).sort_values("points").reset_index(drop=True)  # one-at-a-time changes, largest fall first
display(MOVE.round(1))  # the ranking
n_judg = int(COUNTS.assumptions[COUNTS["kind of statement"] == "model judgment"].iloc[0])  # model judgments
n_emp = int(COUNTS.assumptions[COUNTS["kind of statement"] == "empirical"].iloc[0])  # empirical inputs
n_spon = int(COUNTS.assumptions[COUNTS["kind of statement"] == "sponsor statement or decision"].iloc[0])  # sponsor statements and decisions
stop_of = lambda key: OAT_STOP[next(k for k in OAT_STOP if k.startswith(key))]  # stop chance of one scenario of step 14
print(f"Toy: {BASE_STOP:.1f} - {stop_of('Benefit per mmol/L'):.1f} = about {BASE_STOP - stop_of('Benefit per mmol/L'):.0f} points")  # the toy line
print(f"Of {len(REGISTER)} assumptions: {n_judg} model judgments, {n_spon} sponsor statements or decisions, {n_emp} empirical")  # the counts
if CHECK:  # stop if a quoted number moves
    assert (n_judg, n_spon, n_emp) == (14, 10, 1), (n_judg, n_spon, n_emp)  # quoted below
    assert abs(stop_of("Benefit per mmol/L") - 30.7) < 0.06 and abs(stop_of("LDL-C fades") - 38.7) < 0.06 and abs(stop_of("Lipid worth") - 48.5) < 0.06  # the three large ones
    assert abs(stop_of("LDL-C fade and k") - 12.3) < 0.06 and abs(stop_of("All of them") - 11.9) < 0.06 and abs(stop_of("Effect built") - 73.9) < 0.06 and abs(stop_of("MACE-3 from") - 67.4) < 0.06  # quoted in this step
    assert abs(VALUE["p_futility_stop_dal_rule"] - 0.103) < 0.0005 and abs(VALUE["broadway_stopped_drug_year1"] - 0.11) < 0.005  # 10.3% and 11%, quoted above
    assert abs(stop_of("Event counts") - 70.0) < 0.06 and abs(stop_of("MACE-3 bar") - 69.3) < 0.06 and abs(stop_of("BROADWAY's MACE") - 72.3) < 0.06  # Section 2: about 1 point and less than 1 point
    ks = [v[0] for v in VALUE["k_addon_trials"].values()]  # k of the five add-on trials (step 07)
    assert abs(min(ks) - 0.51) < 0.005 and abs(max(ks) - 1.01) < 0.005 and abs(VALUE["k_addon_trials"]["FOURIER"][0] - 0.61) < 0.005 and abs(VALUE["k_reveal_nonhdl"] - 0.66) < 0.005  # Section 6
    assert abs(VALUE["k_new_drug_bayes"]["p_at_least_1"] - 1 / 30) < 0.005 and abs(VALUE["apob_over_ldl_obicetrapib"] - 0.57) < 0.005 and VALUE["ldl_fall_pct_by_half_year_bw_fade"][2] == 24.0  # 1 in 30; 0.57; 24%
    assert abs(100 * VALUE["lambda1_per_py"] - 4.5) < 0.01 and VALUE["other_exit_per_py"] == 0.02 and abs(min(VALUE["endpoint_width_ratio"].values()) - 1.40) < 0.005 and abs(max(VALUE["endpoint_width_ratio"].values()) - 2.05) < 0.005  # Section 3
    assert abs(VALUE["diabetes_sensitivity_central"]["stop_pct"] - BASE_STOP - 8.6) < 0.06 and abs(100 * np.sqrt(0.6885 * 0.3115 / VALUE["n_worlds"]) - 0.10) < 0.005  # up to about 9 points; simulation error 0.1 point

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.9))  # one chart
order = MOVE.iloc[::-1]  # largest fall at the top
ax.barh(order["assumption changed"].str.wrap(46), order.points, color=NOTE, height=0.6)  # one bar per changed assumption (alternative scenarios in dark grey)
for y, row in enumerate(order.itertuples()):  # one label per bar
    ax.text(row.points + (1 if row.points >= 0 else -1), y, f"{row._2:.1f}%", fontsize=8, va="center", ha="left" if row.points >= 0 else "right", color=INK)  # the stop chance it gives
ax.axvline(0, color=GOLD, lw=2.0)  # the base case
ax.text(0.6, len(order) - 0.45, f"Base case {BASE_STOP:.1f}%", fontsize=8, color=INK, va="bottom")  # label the base case line
ax.set_xlim(-70, 16)  # room for the labels
ax.tick_params(axis="y", labelsize=7.5)  # smaller scenario names
ax.set_xlabel("Change in the chance of an early stop (percentage points)")  # x axis
ax.set_title("Two assumptions carry the answer: k and the LDL-C fall")  # takeaway
fig.savefig(FIG_DIR / "fig01_which_assumptions.png", dpi=300, bbox_inches="tight")  # PNG copy
fig.savefig(FIG_DIR / "fig01_which_assumptions.pdf", bbox_inches="tight")  # PDF copy
plt.show()  # show the chart

# %% [markdown]
# **Figure 1.** Change in the chance of an early stop when one assumption takes its alternative value and all others
# stay as in the base case. Labels: the stop chance that results. Gold line: the base case. Modelled. Source: step 14.
#
# **What it shows.**
#
# - **Of 32 assumptions, 14 are model judgments, 10 are sponsor statements or decisions, and 1 is
#   empirical** (the statin rule). The rest are computed, methods or settings. Measured values enter mostly as
#   checks and as the alternative values.
# - **Three assumptions move the answer by 20 points or more:** k (to 30.7%), the LDL-C fall (to 38.7%) and the lipid
#   worth (to 48.5%). The first two together give 12.3%, almost the whole distance to the measured-inputs scenario's
#   11.9%.
# - **None of the three is an empirical input.** k and the worth are judgments; the LDL-C fall is a company statement.
#   For k and the LDL-C fall, the evidence held in this project leans toward the alternative (step 14, Section 3).
# - **Everything else moves the answer by 5 points or less,** including all the design inputs heard in meetings.
#
# **What Section 10 showed.** The forecast has many assumptions and depends on two: that obicetrapib delivers the
# full statin benefit per mmol/L, and that it holds a 36.5% LDL-C fall for the whole trial.

# %% [markdown]
# ### Check yourself
#
# 1. Why does the event rate not change the chance of a stop?
# 2. Which single assumption would you check first if PREVAIL published its lipid data, and why?
# 3. The statin rule is empirical and well measured. Why is the hazard ratio still uncertain?
#
# <details>
# <summary>Answers</summary>
#
# 1. The interim comes when 1,200 events have happened. A lower rate only makes that day come later. The information in
#    1,200 events is the same.
# 2. The LDL-C fall against placebo over time, in everyone randomized. It tests the 36.5% directly, and it is worth 30
#    points of stop chance.
# 3. Because the rule was measured for statins. Whether obicetrapib delivers all of it (k = 1.0) is a judgment, and
#    other add-on drugs delivered about 0.6 of it.
#
# </details>

# %% [markdown]
# ### Try one change
#
# **Predict first:** the short rule of Section 1 gives a hazard ratio of 0.785 for a 36.5% fall. What does it give for
# BROADWAY's 24% fall: closer to 0.80, 0.85 or 0.90?

# %%
try_mmol = LDL0 * 24.0 / 100 / VALUE["mgdl_per_mmol"]  # a 24% fall in mmol/L
p_cross = stats.norm.sf(C4 + np.log(0.78 ** try_mmol) * np.sqrt(D4I) / 2)  # chance that MACE-4 crosses its bar at that true hazard ratio
print(f"A 24% fall is {try_mmol:.2f} mmol/L; short rule: 0.78 ** {try_mmol:.2f} = {0.78 ** try_mmol:.3f}; needed at the interim: {VALUE['hr_needed']['mace4_interim']:.3f}; chance that MACE-4 crosses: {p_cross:.0%}")  # the answer
if CHECK:  # stop if the answer below stops being true
    assert abs(0.78 ** try_mmol - 0.853) < 0.0005 and abs(try_mmol - 0.64) < 0.005 and abs(p_cross - 0.57) < 0.01, p_cross  # 0.853, 0.64 mmol/L and 57%

# %% [markdown]
# **Answer.** About 0.85: a 24% fall is 0.64 mmol/L and the short rule gives 0.853. That is the true hazard ratio
# before chance, and the trial needs to observe 0.862 or lower. A true effect that close to the bar gives MACE-4 a
# 57% chance of crossing, before k and the MACE-3 test are counted. This is why the LDL-C path matters so much.

# %% [markdown]
# ## Save to the ledger

# %%
rows = pd.DataFrame([
    ("assumption_counts_by_kind", {k: int(v) for k, v in zip(COUNTS["kind of statement"], COUNTS.assumptions)}, "number of assumptions of each kind (32 in all)", "modelled (a count)", "Step 19", "same"),
    ("short_rule_hr", round(float(SHORT_RULE), 4), "hazard ratio from 0.78 per mmol/L applied in full to the base case's LDL-C fall", "modelled (teaching value; not in the forecast)", "CTT 2010; Step 19", "not used"),
], columns=["name", "value", "unit", "status", "source", "alternative"])  # this step's ledger rows
rows.insert(0, "step", THIS_STEP)  # which step wrote them
rows["value"] = rows["value"].map(json.dumps)  # values as text
rows["alternative"] = rows["alternative"].map(json.dumps)  # alternatives as text
ledger_file = Path("outputs/inputs_ledger.csv")  # the ledger file
old = pd.read_csv(ledger_file, dtype=str)  # the ledger so far
ledger = pd.concat([old[old.step != THIS_STEP], rows.astype(str)]).sort_values(["step", "name"])  # replace this step's old rows
ledger.to_csv(ledger_file, index=False)  # write the ledger back
display(rows)  # show the new rows

# %% [markdown]
# **What Step 19 showed.** The forecast makes 32 numbered assumptions and about ten structural ones. Its design
# inputs are sponsor decisions known second-hand, and the answer is not sensitive to them. Its event-rate inputs are
# the least certain and set only the date. Its hazard ratio rests on one strong empirical rule and on two inputs that
# are not empirical: k = 1.0 (a judgment) and a flat 36.5% LDL-C fall (a company statement). Those two carry the
# answer.
