# RunPod Agent Setup

This folder contains the automation agents need in order to use `sdxl-animate` on RunPod. Everything here is operational glue; the rest of the repo stays focused on the package itself.

## Local Prerequisites

- `runpodctl` is installed and configured with `runpodctl doctor`.
- `ssh` and `rsync` are available locally.
- A RunPod SSH key has been added if your account does not already have one:

```bash
runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub
```

## Quick Start From Your Machine

```bash
cp agent-runpod/runpod.env.example agent-runpod/runpod.env
# Edit agent-runpod/runpod.env for GPU, disk, and optional HF_TOKEN settings.

python agent-runpod/runpod_agent.py create
python agent-runpod/runpod_agent.py list
python agent-runpod/runpod_agent.py sync <pod-id>
python agent-runpod/runpod_agent.py bootstrap <pod-id>
python agent-runpod/runpod_agent.py download-models <pod-id>
python agent-runpod/runpod_agent.py smoke-test <pod-id>
python agent-runpod/runpod_agent.py train <pod-id>
```

`create` prints the RunPod API response. Copy the pod id from that output or use `list` to find it.

## Quick Start From Inside A Pod

```bash
cd /workspace
git clone https://github.com/samurzl/sdxl-animate.git
cd sdxl-animate

bash agent-runpod/remote/bootstrap.sh
HF_TOKEN=your_huggingface_token bash agent-runpod/remote/download_models.sh
bash agent-runpod/remote/smoke_test.sh
bash agent-runpod/remote/train.sh
```

`HF_TOKEN` is only needed when the model repository requires authentication or license acceptance.

## Defaults

- Repo on pod: `/workspace/sdxl-animate`
- Model root on pod: `/workspace/models`
- SDXL model id: `stabilityai/stable-diffusion-xl-base-1.0`
- Generated RunPod config: `agent-runpod/.generated/runpod_train.yaml`
- Training output: `runs/runpod-sdxl-temporal-adapter`

Override these in `agent-runpod/runpod.env` locally, or as environment variables on the pod.

## Useful Commands

```bash
python agent-runpod/runpod_agent.py ssh-info <pod-id>
python agent-runpod/runpod_agent.py ssh <pod-id>
python agent-runpod/runpod_agent.py exec <pod-id> 'nvidia-smi'
python agent-runpod/runpod_agent.py write-config <pod-id>
```

The model downloader writes a config that points `checkpoint.path` at the downloaded model directory and leaves datasets explicit. Set `RUNPOD_MANIFEST` if your training manifest is somewhere other than `examples/manifest.jsonl`.
