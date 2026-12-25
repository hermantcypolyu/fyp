# rl-coding-agents

**RL of Small Coding Agents with Verifiable Rewards** — benchmark, NeMo Gym environment,
reward implementation and literature base.

> PolyU BSc (Hons) AI & Information Engineering — FYP 2026/27 · `FYP_enivan_20260513235958`
> Student: Yeung Tsz Chun Herman · Supervisor: LAU Chun-Fai · Industry mentor: NVIDIA AI Technology Center, Hong Kong

---

## Status: controlled optimizer update verified; evaluation remains open

On 2026-10-18, one controlled, one-step GRPO-style LoRA optimizer update was completed using
eight rollouts for a single training task. The update produced finite loss and gradients, changed
LoRA parameters, and its checkpoint reloaded exactly. This verifies optimizer and checkpoint
plumbing only; it does **not** show improved coding performance. Full multi-step or large-scale RL,
a controlled before-and-after evaluation, and held-out evaluation remain incomplete. See
[docs/PHASE_F4_CONTROLLED_UPDATE.md](docs/PHASE_F4_CONTROLLED_UPDATE.md) for the evidence and
[docs/TRAINING_READINESS.md](docs/TRAINING_READINESS.md) for the historical handoff and remaining
work.

**Model plan.** `Qwen2.5-Coder-1.5B-Instruct` is used to validate the reward, the GRPO update and
the closed-loop pipeline. A **3B** model is the final main model, adopted only once that pipeline
is proven. 7B training is an optional extension rather than a graduation requirement, and an A100
is not a current hardware requirement. A Hermes harness comparison is likewise optional, and any
such comparison keeps the model, tasks, reward and verifier identical so that only the harness
varies. Existing 7B results are external baseline pilots, not evidence of this pipeline's effect.

---

## Research question

> **Can multi-component verifiable rewards, combined with GRPO and LoRA, improve the multi-turn
debugging performance of a small coding agent?**

Every experiment in this repository must bear on that question directly; an experiment that does
not is out of scope. The agent is given a failing Python repository, inspects code, edits it with
tools, and runs tests. A verifier grades the hidden test suite and turns the result into a reward,
and that reward is the training signal.

The line of attack is deliberately staged. `Qwen2.5-Coder-1.5B-Instruct` is the working model on
which the reward, the GRPO update and the closed loop are proven; a 3B model is the main final
experiment and is gated on that success; 7B is an optional extension. The report explains why 1.5B
precedes 3B: the reward and the training loop must be validated cheaply before compute is spent on
a larger model.

---

## Quick start (~5 minutes, CPU only)

```bash
git clone <this-repo> && cd rl-coding-agents
uv sync --extra dev          # 1. working environment
make validate                # 2. all 36 tasks pass schema checks
make verify-gold             # 3. every gold patch fixes its task; untouched repo fails
make test                    # 4. reward gates, metrics, sandbox isolation
make smoke                   # 5. one task end-to-end -> a real reward
```

Windows without GNU make: use `./make.ps1 validate`, `./make.ps1 smoke`, etc.

Run `make help` for every target.

---

## What is here

| Path | What it is |
|---|---|
| `benchmark/` | 36 project-specific Python repair tasks (26 train / 10 held-out; authored, textbook-pattern, and real-repo provenance) + schema + validator |
| `envs/coding_env/` | NeMo Gym environment: seven-tool resources server, sandbox, verifier, agent harness |
| `rewards/` | `reward_v1` = normalised hidden-test score, plus six hard gates |
| `analysis/` | pass@k with bootstrap CIs, failure taxonomy, rollout trace schema |
| `configs/` | model / eval / training configs; the controlled Phase F4 optimizer smoke is documented separately |
| `docs/` | literature review, reward design, task authoring guide, ADRs, training handoff |
| `scripts/` | serve a model, smoke one task, verify gold patches |
| `results/` | smoke-test artefacts and local, Git-ignored Phase F4 pilot evidence |

---

## Where to go next

| You want to… | Read |
|---|---|
| See the current status and phased plan | [`docs/CURRENT_PROJECT_STATUS.md`](docs/CURRENT_PROJECT_STATUS.md) ⭐ |
| Present the project to a new audience | [`docs/demo/cantonese_presentation_script.md`](docs/demo/cantonese_presentation_script.md) |
| Walk through the implementation | [`docs/demo/code_walkthrough.md`](docs/demo/code_walkthrough.md) |
| Start RL training | [`docs/TRAINING_READINESS.md`](docs/TRAINING_READINESS.md) ⭐ |
| Understand the reward | `rewards/compose.py` and [ADR 0006](docs/decisions/0006-normalise-reward-against-the-measured-floor.md) |
| Add task #41 | [`docs/task_authoring_guide.md`](docs/task_authoring_guide.md) |
| Understand the NeMo Gym integration | [`docs/nemo_gym_notes.md`](docs/nemo_gym_notes.md) |
| Know why something is the way it is | [`docs/decisions/`](docs/decisions/) |
| See the build history | [`PROGRESS.md`](PROGRESS.md) |

---

## Hard boundaries (see `docs/archive/AGENT_BUILD_SPEC.md` §0.2 and §9)

- No full or multi-step RL run has been completed. One controlled, one-step GRPO-style LoRA
  optimizer update is documented in
  [docs/PHASE_F4_CONTROLLED_UPDATE.md](docs/PHASE_F4_CONTROLLED_UPDATE.md).
- The held-out split is **sealed**; do not open it.
- Hidden tests are never mounted into the agent's sandbox.
- No number appears in any document unless a command produced it and the output is under `results/`.

## Reproducibility & Handoff

### Phase 8 v3 CPU and GPU smoke workflow

The repository includes the frozen train-only Phase 8 v3 evaluator,
CPU provenance preflight, regression tests, and a bounded GPU 0 compatibility
smoke harness at `scripts/phase8_gpu0_smoke.py`.

CPU-only verification does not load a model or access held-out task contents.
From a clean checkout, run:

```bash
uv sync --extra dev
CUDA_VISIBLE_DEVICES='' uv run pytest -q
CUDA_VISIBLE_DEVICES='' uv run ruff check .
CUDA_VISIBLE_DEVICES='' uv run ruff format --check .
CUDA_VISIBLE_DEVICES='' uv run python scripts/phase8_cpu_preflight.py --verify --require-clean-git
```

GPU compatibility is still a separate, authorized step. The smoke harness
does not run coding tasks, training, or the full Phase 8 evaluator. It requires
an external user-issued artifact created by the authorized Polyverse account in
the `gpuusers` group. The artifact is bound to the exact commit, manifest
digest, evaluation-input digest, GPU 0, the current UID, and the purpose
`phase8_v3_gpu_smoke`. Root or sudo access is not required.
The caller must select GPU 0 explicitly and must not rely on the harness to
override device selection:

```bash
uv run python scripts/issue_phase8_user_authorization.py \
  --authorization-file "$HOME/.phase8/authorization.json" \
  --purpose phase8_v3_gpu_smoke \
  --operator-approval "I authorize the bounded Phase 8 v3 GPU 0 smoke test."
timeout --signal=TERM --kill-after=30s 600s \
  env CUDA_VISIBLE_DEVICES=0 uv run python scripts/phase8_gpu0_smoke.py \
  --authorization-file "$HOME/.phase8/authorization.json"
```

Do not create an authorization artifact in the repository. Do not run the
full evaluator with a smoke-purpose artifact. The smoke result is runtime
compatibility evidence only and is not Phase 8 evaluation evidence.

This project is organized to be reproducible and portable so you (or another developer) can continue development on another machine.

- **Python version:** 3.12+ is required. Use the same Python version on other machines for best compatibility.
- **Project setup (minimal steps):**

```bash
# clone the repo
git clone <this-repo-root> && cd rl-coding-agents

# create an isolated environment (recommended):
# Option A: using `uv` (preferred if you use `uv` workflows)
uv venv --python 3.12
source .venv/bin/activate
uv sync --extra dev

# Option B: manually with Python
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if present; otherwise use pyproject tooling
```

- **Environment variables and API keys:** copy `env.example.yaml` to `env.yaml` and fill in provider keys (do NOT commit `env.yaml`).
- **Quick validation:**

```bash
make validate
make test
make smoke    # runs a lightweight end-to-end smoke test
```

- **Reproducible development notes:**
	- Keep the Python runtime at 3.12+. Use the same `uv` and `uv.lock` versions when sharing environments.
	- Do not commit secrets, large model weights, or datasets. Use `env.example.yaml` as a template and a private `env.yaml` for machine-specific secrets.
	- Use branches for feature work and open PRs for mainline changes.

If you want, follow the `HANDOFF.md` file for a concise checklist to move development to another computer.
