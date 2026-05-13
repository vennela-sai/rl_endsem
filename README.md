# K-LLM-TOC (local)

Local Windows implementation of **K-LLM-TOC**:

- **Baseline**: MAPPO on PettingZoo MPE `simple_adversary_v3` (CTDE; shared good policy; separate adversary policy).
- **Novelty loop**: trigger -> Captum IG -> Wikipedia RAG + env-constraint guard -> Aikipedia (Qwen coder) generates adversary script -> safe validate -> inject + tactics library -> holdout-tactics eval -> optional PAC-style bound.
- **Local UI**: run dashboard + diagnostic report viewer + tactics library explorer + prompt-to-RL studio (template-first; safe fallback to constrained custom env from structured uploads).

## Quick start (Windows, conda)

1. Create env (already recommended):

```powershell
conda create -n kllm_toc python=3.11 -y
conda activate kllm_toc
```

2. Install deps:

```powershell
python -m pip install -U pip
python -m pip install -e .[dev]
```

3. Configure `.env` (copy from `.env.example`):

```powershell
Copy-Item .env.example .env
```

4. Start local backend + UI:

```powershell
python -m k_llm_toc.app
```

## Scripts (CLI)

- Train baseline MAPPO:
  - `python scripts/train_mappo.py --profile profiles/offline_train.yaml`
- Run diagnostic pipeline (Levels 0-6):
  - `python scripts/run_diagnostic_pipeline.py --checkpoint checkpoints/mappo.pt`
- Evaluate holdout tactics:
  - `python scripts/eval_holdout_tactics.py --checkpoint checkpoints/mappo.pt --tactics-library tactics_library`

