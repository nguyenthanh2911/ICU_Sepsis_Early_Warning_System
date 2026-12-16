#!/bin/bash
set -euo pipefail

# Load .env if present
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

docker compose up -d --build
sleep 15

bash scripts/setup_db.sh

if [ -d "data/physionet2019/training_setA" ] || [ -d "data/physionet2019/training_setB" ]; then
  echo "Detected PhysioNet 2019 dataset -> preparing Parquet splits & running 4-model benchmark on MLflow..."
  docker compose exec -T ml_service python -m data_pipeline.physionet_loader --data-dir data/physionet2019 --output-dir data/processed
  docker compose exec -T ml_service python -m ml.train --source physionet
else
  echo "PhysioNet 2019 not found -> running synthetic fallback pipeline..."
  docker compose exec -T ml_service python -m data_pipeline.data_generator --patients 20 --hours 24 --output data/synthetic/icu_data_synthetic.csv
  docker compose exec -T ml_service python -m ml.train --source synthetic --data data/synthetic/icu_data_synthetic.csv
fi

docker compose exec -T ml_service python scripts/seed_patients.py

echo "Starting realtime simulation (20 patients)..."
docker compose exec -d ml_service python scripts/simulate_realtime.py
echo "Demo running! Open http://localhost:8000"
echo "View logs: docker compose logs -f ml_service"
