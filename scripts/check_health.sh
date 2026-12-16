#!/bin/bash
set -euo pipefail

ok=0
total=5

if curl -fsS http://localhost:8001/health >/dev/null; then
  echo "ML Service (:8001): OK"
  ok=$((ok+1))
else
  echo "ML Service (:8001): FAIL"
fi

if curl -fsS http://localhost:8002/health >/dev/null; then
  echo "Alert Service (:8002): OK"
  ok=$((ok+1))
else
  echo "Alert Service (:8002): FAIL"
fi

if curl -fsS http://localhost:8003/health/ >/dev/null; then
  echo "Django API (:8003): OK"
  ok=$((ok+1))
else
  echo "Django API (:8003): FAIL"
fi

if curl -fsS http://localhost:8000/ >/dev/null; then
  echo "Frontend SPA (:8000): OK"
  ok=$((ok+1))
else
  echo "Frontend SPA (:8000): FAIL"
fi

if curl -fsS http://localhost:5000/health >/dev/null; then
  echo "MLflow (:5000): OK"
  ok=$((ok+1))
else
  echo "MLflow (:5000): FAIL"
fi

echo "${ok}/${total} services healthy"
