<!-- BEGIN preferred-python-style -->
# Preferred Python style

For Python scripts and notebooks across projects, use clear, compact, step-by-step
scientific Python where appropriate. Prefer readable workflows and small functions.
Apply these defaults to new and edited code; preserve project conventions and follow
explicit task instructions. Do not rewrite unrelated code or add scientific libraries
to projects that do not need them. This preference is self-contained and does not
require access to a reference notebook.

## Structure

- Make the workflow easy to read from top to bottom: configuration, load data,
  inspect, prepare, analyze or model, evaluate, and save results as appropriate.
- In notebooks, use short Markdown headings and focused code cells, each doing
  one understandable task. Keep cells runnable in order from a fresh kernel.
- In scripts, use short section comments (or `# %%` cells when useful for the
  editor) to keep the same readable flow. Keep executable workflow code behind
  a `if __name__ == '__main__':` guard when the script may be imported.
- Use small functions for reusable calculations or substantial logical steps.
  Pass inputs explicitly and return arrays, dictionaries, or DataFrames.
- Prefer straightforward functions and loops. Add classes, configuration
  frameworks, command-line options, or extra modules only when the task needs them.
- Put editable paths, seeds, label mappings, and experiment settings together
  near the start. Use `pathlib.Path` and `/` for constructing paths.

## Python expression and naming

- Use four-space indentation, blank lines between logical steps, and readable
  multiline calls and dictionaries. Prefer single quotes in new code, while
  preserving surrounding conventions in existing code.
- Use familiar scientific aliases: `np`, `pd`, and `plt`. Group imports near
  the top of scripts; notebooks may introduce imports at the relevant section.
- Use `snake_case` for functions and variables and uppercase for configuration
  constants such as `SEED`, `DATA`, `OUT`, and `LABEL_NAMES`.
- Keep conventional names such as `X_train`, `y_train`, `fig`, and `axes`.
  Short loop names are fine locally; use meaningful names for intermediate data.
- Prefer direct NumPy operations, explicit array slicing, and named Boolean
  masks. Use simple `for` loops with `enumerate` or `zip` when they read better.
- Break complicated expressions into named intermediate results. Avoid nested
  comprehensions, clever one-liners, and unnecessary abstraction.
- Use brief comments to explain intent, assumptions, units, or non-obvious
  choices. Use short docstrings and type hints where they clarify a function.

## Scientific analysis and outputs

- Show useful checkpoints: array shapes, dtypes, retained sample counts, and
  concise metrics. Prefer short `print` statements and readable f-strings.
- For comparable results, collect a list of row dictionaries and construct a
  pandas DataFrame when pandas is already appropriate for the task. In notebooks,
  display a rounded table; preserve full precision in saved results.
- Use `fig, axes = plt.subplots(...)` for related plots. Include descriptive
  axis labels and units, readable titles, and legends where needed. Use
  `fig.tight_layout()` or constrained layout and descriptive output filenames.
- Save useful tables and figures to an explicit output directory. Show figures
  inline in notebooks; close figures after saving in batch scripts.
- Set a visible random seed for stochastic work and save sampled row IDs when
  needed to reproduce an experiment. Keep X and y aligned when filtering.
- Make column mappings and any reordering explicit. Preserve the combined
  target representation when the task concerns joint classification or clustering.
- Check relevant shapes, finite values, and documented missing-value sentinels.
  Report excluded rows rather than silently hiding data problems.
- For predictive evaluation, fit preprocessing on training data only. Clearly
  label any independent test-set fitting as exploratory analysis.
- Keep code readable without copying incidental shortcuts from examples:
  do not copy hard-coded sample counts, broad exception handling, or
  `allow_pickle=True` unless the actual task requires them. Keep Colab setup
  and notebook shell commands out of ordinary Python scripts.
- Tie interpretations to computed results. Separate exploratory findings from
  confirmed conclusions, and do not invent output from code that was not run.

<!-- END preferred-python-style -->

