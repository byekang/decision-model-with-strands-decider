#!/bin/bash
# One-time environment build for the workshop notebook instance
# (ml.g5.2xlarge: strands-decider serves the E4B v2 decision model on the local
# GPU — no separate server instance; see the CloudFormation stack).
# Run as root (nohup'd from the notebook lifecycle-config OnCreate).
# Downloads ~16GB of model weights (single full-checkpoint repo); takes ~15-20 min
# on first boot (full stack creation measured ~30 min end to end).
# Everything lands under /home/ec2-user/SageMaker so it survives stop/start.
#
# strands-decider 0.4.0 requires Python >= 3.11, but the notebook's anaconda
# python3 env is 3.10 — so the server venv is built with a uv-managed
# standalone CPython 3.12 (independent of the notebook kernels).
set -x
WORK=/home/ec2-user/SageMaker
LOGS=$WORK/logs
mkdir -p $LOGS
chown ec2-user:ec2-user $LOGS
exec >> $LOGS/bootstrap.log 2>&1

fail() { echo "$1"; su ec2-user -c "touch $WORK/.dmsd_bootstrap_failed"; exit 1; }

echo "===== bootstrap start $(date -u +%FT%TZ) ====="
rm -f $WORK/.dmsd_bootstrap_failed

# uv (static binary) + standalone CPython 3.12 venv for the server.
# CRITICAL: the managed CPython must live on the persistent volume
# (UV_PYTHON_INSTALL_DIR) — everything outside /home/ec2-user/SageMaker is
# wiped on stop/start, and a python under ~/.local would leave the venv
# with dangling symlinks after a restart.
su ec2-user -c "curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=$WORK/.uv sh" || fail BOOTSTRAP_UV_INSTALL_FAIL
su ec2-user -c "UV_PYTHON_INSTALL_DIR=$WORK/.uv-python $WORK/.uv/uv venv --python 3.12 $WORK/venvs/decider" || fail BOOTSTRAP_UV_VENV_FAIL
su ec2-user -c "$WORK/venvs/decider/bin/python -V" || fail BOOTSTRAP_VENV_PY_BROKEN
su ec2-user -c "UV_PYTHON_INSTALL_DIR=$WORK/.uv-python $WORK/.uv/uv pip install --python $WORK/venvs/decider/bin/python 'strands-decider==0.4.0'" || fail BOOTSTRAP_DECIDER_PIP_FAIL

# model weights into the persistent volume: v2 ships as a single full
# checkpoint repo (~16GB, not gated) — no separate base download needed.
su ec2-user -c "HF_HOME=$WORK/hf-cache $WORK/venvs/decider/bin/python -c \"
from huggingface_hub import snapshot_download
snapshot_download('StrandsAgents/strands-decider-E4B-gemma4-v2-2611')
\"" || fail BOOTSTRAP_HF_DOWNLOAD_FAIL

su ec2-user -c "touch $WORK/.dmsd_bootstrap_done"
echo "===== bootstrap done $(date -u +%FT%TZ) ====="
