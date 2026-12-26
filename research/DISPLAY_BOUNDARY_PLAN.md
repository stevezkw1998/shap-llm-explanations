# Follow-up on which printed values fail

This secondary check was motivated by the Banknote display result
(143 invalid six-significant-digit edits among 364 feasible queries).
It is separate from the [primary display protocol](DISPLAY_PROTOCOL.md).
The rule below was recorded before inspecting Rice or HTRU2 display
outcomes. The same models and samples are used. Keep the earlier
descriptive counts and decisions unchanged.

Hypothesis. Over half of the six-significant-digit display failures on
**each** remaining domain are an exact return to a split from its
immediate binary32 predecessor. Require at least 20 failures on each
for this statement. Otherwise report the pattern as domain-dependent
or too sparse. Do not substitute any other explanation post hoc.

Reconstruct the globally exhaustive native continuous answer from all
splits and neighboring binary32 values. Use the original subsets and
check the model and selected indices. Recheck printed tokens and all
per-query success indicators against the recorded primary study.
Characterize the following separately for .6g and .2f.

- Original lower or higher numerical edit relative to the fixed row.
- Whether a changed coordinate is strictly closer to the original
  input and remains inside the bounds. An accepted closer input is
  impossible by minimality. Require zero such acceptances.
- Count exact returns only for lower-valued edits whose immediate
  binary32 successor is a raw split, whose parsed display equals that
  successor and whose native score at that split fails the threshold.
- Count failed original edits that landed exactly on a split and then
  printed below it. Also count all bounds failures and off-direction
  failures so other explanations remain visible.

Use one row as the resampling unit, with all its feature queries
retained in each of 2,500 bootstrap resamples (seed 93003). These
additional measurements do not evaluate language understanding,
human input behavior, real-world feasibility or general compiler
performance.
