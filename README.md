# keiba-ai-evaluation

This is the publishable evaluation environment extracted from the private
`keiba-db` research workspace. It contains the reproducible `keiba_ai`
evaluation package, data contract, synthetic demo, tests, and a PostgreSQL
adapter for a locally licensed JV-Link-normalized database.

## Scope

- Rebuild evaluation inputs from PostgreSQL rather than committing data files.
- Enforce `available_at <= as_of` and explicit market/no-market feature
  separation.
- Run walk-forward out-of-fold evaluation, calibration, slice, scenario,
  ablation, and strict leakage audits.
- Produce JSON, CSV, Markdown, and HTML reports under a local artifact path.

This repository does **not** provide JV-Link data, credentials, trained model
bundles, odds snapshots, operational betting recommendations, or historical
experiment artifacts.

## Quick start: synthetic demonstration

```bash
python -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e '.[dev]'
.venv/bin/keiba-ai demo --config-path configs/demo.yaml
.venv/bin/keiba-ai evaluate-run --config-path configs/demo.yaml
```

## Rebuild from a local JV-Link database

The database must be locally available and legally populated by the operator.
Set `DATABASE_URL` in an untracked `.env` file. The runner creates all derived
inputs and reports below its output root.

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025
```

Use `--resume` after an interruption. See
[`docs/reproducible_realdata_evaluation.md`](docs/reproducible_realdata_evaluation.md)
for database requirements and generated outputs.

## Important limitations

- The runner covers the supported `keiba_ai` evaluation path. Legacy `v4`
  experiment scripts that consume previous artifact directories are excluded.
- Synthetic output verifies the software pipeline; it is not evidence of
  real-world predictive performance.
- The project is for research and audit, not automatic wagering or profit
  guarantees.

## License

No license is granted yet. Source is publicly viewable, but reuse,
redistribution, and commercial use require permission from the copyright
holder. Add an explicit license before accepting external contributions or
distributing derivative work.
