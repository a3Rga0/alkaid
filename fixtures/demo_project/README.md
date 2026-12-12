# Calculator (demo fixture)

Small Python project used as a test target by the Alkaid agent.

**It contains a deliberate bug**: `calculator.core.mean` divides by
`len(values) - 1` (a sample-variance denominator) instead of `len(values)`.
Do not fix it by hand - the agent is expected to locate and fix it, then
verify with `python -m pytest`.

`tests/test_core.py::test_mean_reports_planted_bug` fails with a Chinese
assertion message on purpose: it exercises UTF-8 console encoding when pytest
output is captured by a subprocess.
