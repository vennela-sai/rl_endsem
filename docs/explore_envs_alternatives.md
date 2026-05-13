# Alternatives when Explore Envs still shows errors

You do **not** have to “green” every row on Windows. For anything that needs heavy native builds (Atari ALE, OpenSpiel/Hanabi), the reliable alternatives are **run under Linux** or **use a different env id** that already works.

---

## 1. One shell: fix what pip *can* fix (no OpenSpiel)

```powershell
pip install "shimmy[gym-v21]" flax jax gymnasium-robotics
pip install ale-py
```

Then **Linux or WSL** for the rest (see below). On Windows, skip OpenSpiel entirely.

| Symptom | Easiest fix |
|--------|-------------|
| `GymV21Environment` / `GymV26Environment` | `pip install "shimmy[gym-v21]"` (or `shimmy[gym-v26]`) |
| `phys2d/*`, `tabular/*` — **No module named 'flax'** | `pip install flax jax` |
| **`pip install flax` → WinError 206 (path too long)** | Put conda on a **short path on `E:\`** (see below) **or** enable Windows long paths — details in **`optional_environment_dependencies.md`** → JAX / Flax |
| **MuJoCo v2/v3 “moved to gymnasium-robotics”** | Use **`Ant-v4` / `HalfCheetah-v4` / …** (you already have **ok**). Optional: `pip install gymnasium-robotics` if you need legacy robotics ids. |

**Example — short conda prefix on `E:` plus Windows long paths:**

Orbax (dependency of current Flax) uses paths longer than the old **260-character** limit unless **long paths** are enabled. Put the env on **`E:\`** *and* enable **`LongPathsEnabled`** — see **`optional_environment_dependencies.md`** → JAX / Flax.

```powershell
conda create -y -p E:\ve\ml_gpu26 python=3.10
conda activate E:\ve\ml_gpu26
pip install jax flax
```
| **Pusher-v4** (only on older MuJoCo) | Use **`Pusher-v5`** (already ok). |
| **Blackjack-v1** — Tuple observation | **No pip fix.** Preflight does not support tuple obs; ignore or pick another env. |

---

## 2. PettingZoo Atari — `ALE_new` not found (after installing packages)

This means the **native ALE library** did not load correctly (wrong/missing DLL, or version skew), not just “missing pip name”.

**Try (same env):**

```powershell
pip install -U ale-py "multi-agent-ale-py"
```

**If still broken on Windows:** run the same installs under **WSL Ubuntu** or a **Linux** machine — Atari + ALE is far more reliable there.

---

## 3. Hanabi (`pyspiel` / OpenSpiel)

`pip install open_spiel` on Windows requires a full **C++17** toolchain and often still fails.

**Alternatives:**

- **Ignore** `classic.hanabi_v5` in Explore Envs.
- **WSL2 + Ubuntu** + `pip install open_spiel` (or conda-forge if available).
- **Docker** Linux container with Python + OpenSpiel build deps.

---

## 4. “I want everything working” — practical setup

1. **Windows host:** use K-LLM-TOC for wizard, jobs, MPE, highway, etc. (already fine).
2. **WSL2 Ubuntu:** create a venv, `pip install -e .` plus `docs/requirements-optional-explore-envs.txt` + `ale-py` + `multi-agent-ale-py` + `open_spiel` (if building OpenSpiel succeeds).
3. Run **`python -m k_llm_toc.app`** inside WSL and open `http://127.0.0.1:8000` from Windows browser — Explore Envs preflight runs in WSL where builds succeed.

---

## 5. Warnings in the terminal (PettingZoo / Gym)

- **`observation_spaces` dictionary is deprecated** — comes from PettingZoo; harmless until PettingZoo updates APIs.
- **“Gym has been unmaintained…”** — some dependency still imports old **`gym`**; safe to ignore unless something breaks. Prefer **Gymnasium** everywhere in new code.

These do **not** block training for envs that already show **ok** in the table.
