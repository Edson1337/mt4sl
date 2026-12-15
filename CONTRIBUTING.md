# Contributing to MT4SL

How to set up, which data rules apply, and how to connect a new system under test (SUT) by writing a manual adapter.
Read the [README](README.md) first.

## Access

- The repository is private: ask the maintainer to add your GitHub user as a collaborator.
- For Colab, create a **fine-grained, read-only** GitHub token (*Contents: read*) for this repository only and store
  it in Colab *Secrets* as `GITHUB_TOKEN`. Never paste a token into a cell, a file or a message.
- Use **your own** Google Drive. Nobody shares their Drive data folder (see the data rules).

## Data rules (mandatory)

- **ASL Citizen** (Microsoft Research license, accepted by use): non-commercial research only; the data must **not be
  passed on**, so nobody in the group can give you a copy. If you need it, download your own copy from Microsoft;
  at the end of the research delete it with every copy (Drive trash included).
- **WLASL**: C-UDA, research only. Each person downloads their own copy. Treat the OpenHands pose files derived from
  it with the same rules.
- Never commit videos, keypoints (`.npz`, `.pkl`), weights (`.pt`, `.ckpt`), archives or data files. `.gitignore`
  blocks most of them; check `git status` before every commit.
- No video frame of a participant in figures, slides or papers. Tables and plots are fine.
- Code from private projects never goes to Colab, Drive or an LLM API.

## Environment

### Tests (any machine, no GPU)

```bash
git clone https://github.com/Edson1337/mt4sl.git && cd mt4sl
uv run --no-project --with pyyaml --with "numpy<2" --with pandas --with pytest --with tqdm \
  --with opencv-python-headless --with pydantic --with langgraph --with openai --with anthropic python -m pytest -q tests
```

All tests must pass before you change anything. If one fails on a clean clone, report it.

### Colab (to run models)

1. *Runtime → Change runtime type*: a **T4** is enough for inference and uses fewer compute units.
2. Clone with the token from Secrets:
   ```python
   from google.colab import userdata
   import subprocess
   tok = userdata.get('GITHUB_TOKEN')
   subprocess.run(['git', 'clone', f'https://x-access-token:{tok}@github.com/Edson1337/mt4sl.git',
                   '/content/mt4sl'], check=True)
   ```
3. Mount your Drive and keep there everything that must survive the session (weights, data, results):
   `from google.colab import drive; drive.mount('/content/drive')`. Anything only in `/content` is lost when the
   session ends, and on the Pro plan it ends when the browser closes.
4. `seed_validation.ipynb` expects the maintainer's ASL Citizen sample; you do not need it to write adapters.

## OpenHands SUTs (WLASL)

- Code and checkpoints (ST-GCN, SL-GCN, SignBERT and WLASL splits, 139 MB):
  `bash setup/04_openhands.sh <dest>` (on Colab use a Drive folder as `<dest>`).
- Pose data already extracted by OpenHands (MediaPipe, 1 GB, Zenodo record 6674324):
  ```bash
  wget -c -O <dest>/WLASL_poses.zip "https://zenodo.org/record/6674324/files/WLASL.zip?download=1"
  ```
  Enough for accuracy sanity, `train_data()` and training references.
- WLASL **videos** are only needed for the injection-equivalence check (5 videos are enough). See the
  [official repository](https://github.com/dxli94/WLASL); many YouTube links are dead.
- OpenHands was built with MediaPipe 0.8 and an older PyTorch Lightning: use a separate environment and **record every
  version that worked**.

## Writing a manual adapter

Manual adapters are the **reference** the agent is compared against. Study `adapters/asl_citizen_stgcn.py`, its spec
`adapters/asl_citizen_stgcn.spec.json`, `mt4sl_agent/contracts.py` and `mt4sl_agent/validation.py`.

1. **Run the SUT** on one video with its own code, and note versions, commands and problems.
2. **Write `adapters/<sut>.py`** with:
   - `predict_video(video_path) -> dict`: extract keypoints with **the SUT's own extractor** and return
     `{"topk": [[gloss, prob], ...]}`: top-5, softmax probabilities, best first (`[[answer, 1.0]]` if the SUT only
     gives its answer);
   - `predict_keypoints(npz_path) -> dict`: the same, from extracted keypoints (keypoint SUTs only);
   - `normalize(npz_path) -> list`: the model's exact input after normalization, as nested lists (keypoint SUTs only);
   - `vocabulary() -> list[str]`: glosses in the order of the model outputs;
   - `train_data() -> list[dict]`: `{"video": path, "gloss_or_sequence": gloss, "signer": id}` per train sample.
3. **Write `adapters/<sut>.spec.json`** in the `InterfaceSpec` format: for each field, the value and the **evidence**
   (file **and line** in the SUT repository). Use `unknown` with a justification when the code does not say.
4. **Validate** with `mt4sl_agent.validation.validate_adapter(adapter, spec, samples)`: shape, top-1 accuracy ≥ 80% on
   10 train samples, and agreement between `predict_video` and `predict_keypoints`.
5. **Gloss map** (WLASL SUTs): glosses that also exist in ASL Citizen (same sign, different spelling counts).

### Time log (it becomes data in the paper)

Per SUT, record start and end time of each step (install, reading the code, adapter, spec, validation), the number of
attempts and the main difficulties, **as you go**, never reconstructed later. This is the human baseline the agent is
compared with. If you use a coding assistant, write it down.

### Isolation

Manual adapters and specs are **never shown to the agent**: do not paste them into LLM chats. The agent runs with
`adapters/` as a blocked root.

## Git workflow

- One branch per task (`git checkout -b ic/openhands-stgcn`) and a pull request to the maintainer; never push to `main`.
- Code, identifiers, comments and commit messages in English; small commits; tests passing before each commit.
