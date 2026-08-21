# Remote Development Environment

## Connection

- Host: `172.16.66.79`
- SSH port: `10391`
- User: `root`
- Remote workspace root: `/workspace/sop_server`
- Remote project directory: `/workspace/sop_server`
- Authentication: password supplied out of band; never persist it in this
  repository, logs, generated configuration, or shell history.

## Execution policy

- Training, tests, inference, and report/visual validation run on the remote
  host only.
- The local and remote project paths map to the same persistent storage. Edit
  and generated files written below the project root are immediately visible
  from both environments; do not copy through `/tmp`.
- Put Python bytecode, model weights, downloads, runs, and reports in explicit
  project paths (`.cache/`, `data/`, `runs/`, and `reports/`).
- Do not create a commit when this task is complete.

## Observed environment on 2026-08-11

- Ubuntu 22.04, Python 3.10.12
- PyTorch `2.3.0a0+6ddf5cf85e.nv24.4`
- torchvision `0.18.0a0`
- CUDA runtime reported by PyTorch: 12.4
- Approximately 157 GiB RAM
- More than 120 GiB free project storage during inspection
- `/dev/nvidia*` device nodes exist, but `nvidia-smi` reports
  `Failed to initialize NVML: Unknown Error`
- `torch.cuda.is_available()` is false and reports zero CUDA devices

CPU smoke tests are valid. A requested CUDA training run must fail preflight
until the host/container GPU exposure is repaired.

