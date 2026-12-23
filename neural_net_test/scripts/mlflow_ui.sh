#!/usr/bin/env bash
# Open the local tracking database without exposing the dashboard on the network.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p .mlflow
export MLFLOW_ENABLE_TELEMETRY=false
export MLFLOW_DISABLE_AGENT_HINT=1
exec .venv/bin/mlflow server --backend-store-uri "sqlite:///$PWD/.mlflow/mlflow.db" \
    --host 127.0.0.1 --port 5000 --workers 1 --no-serve-artifacts
