# Progress

## Phase 1 — Data collection

- Implemented `src/config.py` and `src/fetch_data.py`.
- Fetched Open-Meteo archive data with 33 annual site requests, 3 retries and 1-second pacing.
- All sites contain 4,018 rows with continuous dates from 2015-01-01 through 2025-12-31.
- Missing dates: 0 per site.
- NaN percentage: 0.000% for every hourly/daily variable at every site.
- Problems: none.

