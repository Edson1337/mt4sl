# MT4SL: metamorphic testing process for sign language recognition

**MT4SL** is a metamorphic testing (MT) process for sign language recognition (SLR) models. This repository holds:
- the **test harness** (A3-A8): seeds with novel signers, validity filter, metamorphic relations MR0-MR5, N1 oracle
  and report (`mt4sl_val/`);
- the **SUT adaptation agent** (A1-A2): an analyst and a programmer role in a LangGraph graph, inside a constrained
  harness, that write the adapter connecting a new SUT to the process (`mt4sl_agent/`).

A seed is a test case with a **novel signer**: a signer the model never saw in training.

For keypoint models, a seed is a train video whose keypoints are perturbed with a synthetic signer identity: body
proportions, movement amplitude and rhythm, at the calibrated 2x intensity. The perturbed keypoints go straight to the
model, with no video rendering. Every candidate passes a **validity filter**:

- **C1, novelty:** the distance to the nearest same-gloss train video, measured in the model's input space, is at
  least as large as for held-out ASL Citizen signers (the gold standard).
- **C2, preservation:** the sign is kept. This requires three things: a DTW distance to the original within the
  natural variation between signers, a nearest neighbour from the same gloss, and the hands still present.
- **C3, recognition:** the model's top-1 is the correct gloss.

Each seed also gets an unperturbed **control**, which measures the effect of the pipeline itself.

For pixel models, seeds are real held-out signers. Video generators (SynLibras, SMPL-X) were evaluated and closed as
negative results; see [`legacy/`](legacy/README.md).

New contributors (setup, data rules, writing a SUT adapter): see [CONTRIBUTING.md](CONTRIBUTING.md).

## Structure

```
seed_validation.ipynb     # notebook (Colab on a local runtime or on a hosted VM)
config.yaml               # paths and parameters; config.colab.yaml overlays it on Colab
sut_wrapper.py            # official ASL Citizen I3D and ST-GCN (systems under test)
mt4sl_val/                # sample, keypoints, perturbation, validity, sut, vjepa, stages, report, checks,
                          # mrs (metamorphic relations MR0-MR5), oracle (N1) and pipeline (A3-A8 for one SUT)
adapters/                 # manual reference adapters + reference specs (ASL Citizen I3D and ST-GCN); never shown to the agent
mt4sl_agent/              # SUT adaptation agent: contracts, constrained tools, validate_adapter, A1-A2 loop, prompts
setup/                    # installation (WSL: 01, 02, 03; Colab: colab.sh; OpenHands: 04; Drive sync: drive.sh)
tests/                    # pytest, no GPU needed
legacy/                   # frozen video generators (negative results)
```

## Workstation (WSL)

1. Copy `setup/wslconfig.example` to `C:\Users\<you>\.wslconfig` and run `wsl --shutdown`. The NVIDIA driver lives on
   Windows only.
2. Clone this repository into `~/mt4sl` and run, in order: `bash setup/01_base_wsl.sh` (twice: the
   first run installs Miniforge), `bash setup/02_env_mt4sl.sh`, `bash setup/03_suts.sh`.
3. Data: `bash setup/drive.sh pull` brings the splits and the sample videos from Drive (see below). The first time,
   run `rclone config` and create a remote named `gdrive`.
4. Start Jupyter with `bash setup/start_jupyter_colab.sh`. In Colab, choose *Connect to a local runtime* and paste the
   URL.
5. At the end of the shift, run `bash setup/drive.sh push`, `git push` and `wsl --shutdown`.

The SUT wrapper reproduces the authors' test preprocessing with two differences:
- the I3D always pads short videos with the last frame, where the authors pick the first or last frame at random;
- the ST-GCN uses MediaPipe 0.10.15 instead of 0.8.11. (The feasibility study used 0.10.14, which is no longer on PyPI
  since 12/2026; the reproducibility check in notebook section 8 compares both.)

## Colab with a cloud GPU (default)

The same notebook runs on a hosted Colab VM with the `colab` profile: one GPU, no conda, and the work folder in Drive.
The workstation and Colab use separate work folders, so both can run at the same time on **different sections**.

- **Once:** create a read-only GitHub token for this repository and store it in Colab Secrets as `GITHUB_TOKEN`.
- **Each session:**
  1. Pick a GPU. A100, L4 or T4 work; the G4 (Blackwell) does not work with the pinned torch 2.4.1.
  2. Run the first code cell. It mounts Drive, clones the repository, runs `setup/colab.sh` and restarts the kernel
     the first time. Run it again after the restart.
- **Python:** MediaPipe 0.10.15 needs Python ≤ 3.12. On a Python 3.13 VM, `setup/colab.sh` creates a Python 3.10 venv
  (`/content/venv312`) and `setup/colab_run.sh` runs the notebook headless in it (inside `tmux` on the VM).
- **Sessions:** on the Pro plan a session ends when the browser closes. Check your compute units with `colab usage`
  (Colab CLI).

## Data in Google Drive (decided on 12/12/2026)

```
MyDrive/mt4sl/
├── data/ASL_Citizen.zip     # 43 GB, downloaded once
├── data/ASL_Citizen/        # splits and sample videos (~100 MB), extracted by notebook section 1
├── work_colab/              # colab profile work folder
└── work_workstation/        # copy of the workstation work folder (setup/drive.sh push)
```

ASL Citizen videos are personal data. The Microsoft Research license requires "strict confidence", forbids sharing
with third parties and requires deleting the data and every copy at the end of the research. For that reason the Drive
folder is private and never shared.

To get the zip once, run this in a Colab cell with Drive mounted, using the direct link from the ASL Citizen download
page:

```
!wget -c -O /content/drive/MyDrive/mt4sl/data/ASL_Citizen.zip "<direct link>"
```

## Outputs (in `paths.work`)

- `sample/manifest.csv`
- `thresholds/thresholds.json`
- `generation/<strategy>/<seed>/<identity>/keypoints.npz` and `meta.json` (identity, hash, times)
- `evaluation/results.csv`, `sweep.csv`, `summary.csv`, `sut_originals.csv` and `figures/`

## Tests

```
pytest -q tests
```

The tests check the profile overlay, extraction from the zip, that the 2x config reproduces the calibrated
identities, the MR properties (neutral levels are the identity, determinism, missing hands stay missing), and the
agent harness with a fake SUT and a scripted LLM: tool constraints, `validate_adapter` against adapter mutants, and
the feedback loop (retry, fallback to the manual adapter, ablation without feedback).

## Agent (A1-A2)

`mt4sl_agent.loop.run_agent(analyst, programmer, validate, sut_repo, output)` is a LangGraph graph. It runs the analyst (read-only tools) and
the programmer (writes only `adapter.py` in `output`), validates the adapter and retries up to 3 times with the
failed check as feedback; on the third failure it returns a diagnosis and the process uses the manual adapter. With
`pipeline=` (e.g. `mt4sl_val.pipeline.run_pipeline` bound to a config) the graph's last node runs the whole test
harness (A3-A8) with the approved adapter, or with `manual_adapter` after the third failure. The roles are plain
callables, so the LLM is plugged in later (pilot) and the tests use scripted ones.

**LLM roles.** `mt4sl_agent.llm.make_roles(LLM())` returns the analyst and the programmer backed by a real model.
Copy `.env.example` to `.env` (git-ignored) and set `AGENT_PROVIDER` (`openrouter`, `openai`, `gemini`, `anthropic`,
`ollama`, `vllm`), `AGENT_MODEL` and the provider's key; `load_env()` reads it without overriding variables already
set (Colab Secrets). OpenAI-compatible providers use the `openai` SDK; Anthropic uses its native SDK. `LLM.usage`
accumulates calls, tokens and cost (cost only where the provider reports it, e.g. OpenRouter).

```python
from mt4sl_agent.llm import LLM, load_env, make_roles
load_env()
analyst, programmer = make_roles(LLM())
record = run_agent(analyst, programmer, validate, sut_repo, output, blocked_roots=[adapters_dir])
```

`mt4sl_val.pipeline.run_pipeline(spec, adapter, cfg)` also runs alone (no LLM). It writes `seeds.csv` (with the
rejection reason), `verdicts.csv` (seed x MR x level, verdict kept/weak/strong) and `mr_summary.csv` (violation
rates; an MR is effective only above the MR0 noise) under `evaluation/<sut>/`. Agents never read
media or data: the tools refuse them, and every call goes to a JSONL log.

## Cleanup at the end of the research

The ASL Citizen license requires deleting the data and its copies:
- **Drive:** delete `MyDrive/mt4sl/data/` and the `.npz` files in the `work_*` folders, then empty the Drive trash.
  Deleted files stay in the trash for 30 days.
- **WSL:** delete `~/data/ASL_Citizen`. Then compact the WSL virtual disk: run `wsl --shutdown`, and in an
  administrator PowerShell run `diskpart` with `select vdisk file=<ext4.vhdx>`, `attach vdisk readonly`,
  `compact vdisk` and `detach vdisk`.
