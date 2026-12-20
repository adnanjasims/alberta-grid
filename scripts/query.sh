#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

#execute each statement in sql/analytics_queries.sql against the local DuckDB warehouse
exec "$PY" - <<'EOF'
from pathlib import Path
import duckdb

db_path=Path("artifacts/lakehouse/alberta_grid.duckdb")
if not db_path.exists():
    raise SystemExit("Lakehouse DB missing. Run ./scripts/run.sh all --offline first.")

sql_text = Path("sql/analytics_queries.sql").read_text(encoding="utf-8")
statements = [s.strip() for s in sql_text.split(";") if s.strip() and not all(l.strip().startswith("--") or not l.strip() for l in s.splitlines())]

with duckdb.connect(str(db_path), read_only=True) as con:
    for idx, stmt in enumerate(statements, start=1):
        print(f"\n=== Query {idx} ===")
        print(con.execute(stmt).df().to_string(index=False))
EOF
