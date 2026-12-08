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
# # PREVAIL step 03: The 2026 endpoint change
#
# **Version v03, 8 December 2026.** One step of the PREVAIL forecast. No PREVAIL outcome data are public on this date.
# The forecast numbers are the same as in v02; v03 only splits the work into steps.
#
# **What this step solves.** How many events counting all coronary revascularizations adds, and whether those events respond to LDL-C lowering.
#
# This notebook first runs the earlier steps silently, so it uses the same data, settings and random draws. Section
# numbers inside the step are those of the v02 main report.

# %%
from pathlib import Path  # file paths that work on Mac and Windows
if "run_earlier_steps" not in globals():  # a fresh kernel: run step 00 (settings and tools) first
    exec(compile(Path("step00_settings.py").read_text(encoding="utf-8"), "step00_settings.py", "exec"), globals())  # settings
run_earlier_steps("03", globals())  # run steps 01 to 02 silently, once per kernel
THIS_STEP = "03"  # this step's number
CHECK_MODE = "assert"  # "assert" stops the run if a quoted number moves; "record" only prints the values
FIG_DIR = Path(f"figures_step{THIS_STEP}")  # this step's chart folder
FIG_DIR.mkdir(exist_ok=True)  # make it if it is missing
FIG_NO = 0  # figure numbers restart in each step
print(f"Step {THIS_STEP}: earlier steps loaded ({', '.join(STEPS_DONE)})")  # confirm

# %% [markdown]
# ## Step 03. The 2026 endpoint change
#
# **The question.** How many events counting all coronary revascularizations adds, and whether those events respond to LDL-C lowering.

# %% [markdown]
# ## Section 4. The 2026 endpoint change
#
# **The question.** What did widening "urgent coronary revascularization" to "all coronary revascularization" add,
# and does revascularization respond to LDL-C lowering like the other parts of MACE?
#
# **Why it matters.** More events give more power. But if elective procedures respond less to the drug, they dilute
# the hazard ratio.
#
# **What we do.** We take two primary sources. FOURIER (evolocumab) reports urgent and elective revascularizations
# separately in its placebo arm. The Cholesterol Treatment Trialists' (CTT) 2010 meta-analysis reports the risk
# reduction for each type of event per 1 mmol/L of LDL-C lowered.
#
# **Toy example: adding a softer event type.** A trial has 100 hard events with HR 0.80, and adds 30 elective
# procedures with HR 0.90. The composite then has 130 events with a log HR of about
# (100 × ln 0.80 + 30 × ln 0.90) / 130 = ln 0.82. Power rises with √130 / √100 = 1.14, and the effect falls from
# 20% to 18%. The net change in Z is 1.14 × ln 0.822 / ln 0.80 = 1.00: more events and a weaker effect give
# about the same power.

# %%
toy_lhr = (100 * np.log(0.80) + 30 * np.log(0.90)) / 130  # toy: event-weighted log HR of the wider composite
toy_gain = np.sqrt(130 / 100) * toy_lhr / np.log(0.80)  # toy: ratio of expected Z, wider against narrower
print(f"Toy: composite HR = {np.exp(toy_lhr):.3f}; expected Z changes by a factor {toy_gain:.2f}")  # toy result

# %%
show_source("src_fourier_tab2.png",
            "Sabatine MS et al. Evolocumab and clinical outcomes in patients with cardiovascular disease (FOURIER). "
            "N Engl J Med 2017;376:1713-22, Table 2, page 1718. Peer-reviewed.")  # FOURIER table screenshot

# %%
FOURIER_URGENT, FOURIER_ELECTIVE, FOURIER_ANY_REVASC = 547, 504, 965  # placebo patients with each revascularization (Table 2, p.1718)
FOURIER_HR_URGENT, FOURIER_HR_ELECTIVE = 0.73, 0.83  # hazard ratios for urgent and elective revascularization (Table 2)
FOURIER_CTTC = 1512  # placebo patients with coronary death, MI, stroke or any coronary revascularization (Table 2)
FOURIER_MI, FOURIER_STROKE = 639, 262  # placebo patients with MI and with stroke (Table 2)
elective_only = FOURIER_ANY_REVASC - FOURIER_URGENT  # placebo patients whose only revascularizations were elective
overlap = FOURIER_CTTC / (FOURIER_MI + FOURIER_STROKE + FOURIER_ANY_REVASC)  # share of component counts that are first events
added_low = elective_only * overlap / FOURIER_CTTC  # added events, if electives were first events as often as others
added_high = elective_only / (FOURIER_CTTC - elective_only)  # added events, if every elective-only patient was a first event
print(f"Elective-only revascularization patients in FOURIER placebo: {elective_only}")  # print
print(f"Events added by counting elective procedures: about {added_low:.0%} to {added_high:.0%} of the narrower count")  # range
check("added_low", added_low, 0.22, 0.01)  # quoted below
check("added_high", added_high, 0.38, 0.01)  # quoted below

# %%
show_source("src_ctt2010_abstract.png",
            "Cholesterol Treatment Trialists' (CTT) Collaboration. Efficacy and safety of more intensive lowering of LDL "
            "cholesterol. Lancet 2010;376:1670-81, Summary (Findings), page 1670. Peer-reviewed.")  # CTT screenshot

# %% [markdown]
# **How the numbers here are made.** In FOURIER's placebo arm, 965 patients had any coronary revascularization and
# 547 had an urgent one, so at most 418 had only elective ones. If all 418 were first events, they would add 38% to the
# narrower count; if they were first events as often as other components (81% of component counts were first events),
# they would add 22%. CTT 2010 gives 0.76 per mmol/L for any coronary revascularization and 0.76 for major coronary
# events (statin against control, Figure 2, page 1674; summary 0.78 for all major vascular events).
#
# **What it shows.** Counting all revascularizations adds about 22% to 38% MACE-4 events (modelled from FOURIER
# placebo counts). The company later said "about 20%" (Goldman Sachs conference transcript, 9 June 2026), a little
# below this range. Revascularization responds to LDL-C lowering like coronary
# events in CTT. In FOURIER, the elective HR (0.83) was weaker than the urgent HR (0.73). The model therefore gives
# revascularization its own CTT values by year (Section 5), not the coronary values.
#
# **What would change this view.** PREVAIL's own split of urgent and elective procedures, if published.
#
# **What Section 4 showed.** The 2026 change adds about 20-38% more MACE-4 events. Revascularization responds to
# LDL-C lowering about as much as heart attacks over the long run, though elective procedures responded a little
# less in FOURIER. The change raises power for MACE-4; it does nothing for MACE-3.

# %% [markdown]
# ### What step 03 passes on
#
# The values below go to `outputs/step03.json` and to the shared ledger `outputs/inputs_ledger.csv`, with their unit, status and source.

# %%
save_outputs(THIS_STEP, [("added_events_low", added_low, "share of the narrower MACE-4 count", "modelled from FOURIER placebo counts", "FOURIER NEJM 2017, Table 2"),
 ("added_events_high", added_high, "share of the narrower MACE-4 count", "modelled from FOURIER placebo counts", "FOURIER NEJM 2017, Table 2")])  # save this step's inputs to the ledger

# %% [markdown]
# **What Step 03 showed.** Counting all revascularizations adds about 20-38% MACE-4 events (company: about 20%). It raises power for MACE-4 and does nothing for MACE-3.
