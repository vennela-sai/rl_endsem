# Optional dependencies for Explore Envs (Gymnasium / PettingZoo)

The **Explore Envs** page preflights every registered environment. A row with **Status = error** usually means an **optional** pip or system package is missing. That is expected on a minimal install.

Install only what you need, or use the consolidated file at the bottom if you want the catalog to go mostly green.

For a **short alternatives matrix** (WSL vs pip vs skip), see **`docs/explore_envs_alternatives.md`**.

---

## Already defined in this repo (`pyproject.toml`)

These extras wrap common bundles:

```powershell
pip install -e ".[highway]"    # curated self-driving wizard → highway-v0
pip install -e ".[mujoco]"    # MuJoCo-backed Gymnasium tasks (Ant, HalfCheetah, …)
pip install -e ".[box2d]"      # Box2D tasks (LunarLander, CarRacing, BipedalWalker, …)
pip install -e ".[all_envs]"   # highway + mujoco + box2d extras together
```

---

## Gymnasium rows from your UI (by error pattern)

### MuJoCo (`MuJoCo is not installed`, `gymnasium[mujoco]`)

```powershell
pip install "gymnasium[mujoco]"
```

Also installs the `mujoco` Python bindings Gymnasium expects.

### Older MuJoCo v2/v3 IDs (`moved to gymnasium-robotics`)

Some **`Ant-v2`**, **`HalfCheetah-v3`**, etc. are **not** in core Gymnasium anymore; use **`gymnasium-robotics`** and the env IDs from that project, or stick to **`-v4` / `-v5`** IDs with `gymnasium[mujoco]`:

```powershell
pip install gymnasium-robotics
```

### Box2D (`Box2D is not installed` … `gymnasium[box2d]`)

**Windows:** install [SWIG](https://www.swig.org/) and ensure it is on `PATH` (many Conda users: `conda install swig`), then:

```powershell
pip install "gymnasium[box2d]"
```

### Shimmy – OpenAI Gym compatibility envs (`shimmy[gym-v21]`)

```powershell
pip install "shimmy[gym-v21]"
```

(or `shimmy[gym-v26]` depending on what you need.)

**Explore Envs note:** `GymV21Environment-v0` / `GymV26Environment-v0` are **wrappers**, not fixed toy tasks. They require an **inner legacy Gym `env_id`** when you call `gym.make`. After Shimmy is installed, this app probes them with **`CartPole-v1`** so the catalog can show **ok** and dimensions for that probe; your own jobs should pass the inner env you intend when building those wrappers manually.

### JAX / Flax – `phys2d/*`, `tabular/*` (`No module named 'jax'` or `'flax'`)

Those env ids import **Flax** (not JAX alone):

```powershell
pip install jax flax
```

GPU builds are platform-specific; see [JAX installation](https://jax.readthedocs.io/en/latest/installation.html).

**Windows — `OSError: [WinError 206] The filename or extension is too long`**, or **`[Errno 2] No such file or directory`** under `orbax\checkpoint\...`, while installing **Flax** (it pulls **`orbax-checkpoint`**, which contains very deep directory trees):

**Root cause:** the legacy **260-character** `MAX_PATH` limit unless **long paths** are enabled system-wide. A prefix under `C:\Users\...\miniconda3\envs\...` almost always blows past that once Orbax unpacks.

**Do both** for the least pain:

1. **Turn on NTFS long paths** (one-time — then **reboot**). This writes **`HKLM`**, so it **must** run from **PowerShell “Run as administrator”**. A normal shell raises `Requested registry access is not allowed`.

   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
     -Name "LongPathsEnabled" -PropertyType DWORD -Value 1 -Force
   ```

   **GUI alternative (still needs admin):** Local Group Policy Editor (`gpedit.msc`) → **Computer Configuration** → **Administrative Templates** → **System** → **Filesystem** → **Enable Win32 long paths** → **Enabled**.

   Confirm later with:

   ```powershell
   (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem").LongPathsEnabled  # should be 1
   ```

2. **Use a short conda prefix on `E:`** (or another drive) so paths stay shorter even with long paths off on older tooling:

   ```powershell
   conda create -y -p E:\ve\ml_gpu26 python=3.10
   conda activate E:\ve\ml_gpu26
   pip install jax flax
   ```

   Adjust `E:\ve\ml_gpu26` to any short folder on `E:` (`E:\m\py` works too).

If **`LongPathsEnabled`** stays **`0`**, **`pip install flax`** can fail **even** under `E:\...` because Orbax’s wheel still nests deeper than 260 characters from the drive root.

### Blackjack tuple observation (`Unsupported observation space: Tuple(...)`)

This env uses a **tuple** observation space; the preflight helper does not support it. **No pip fix** — use another Blackjack variant or ignore that row.

---

## PettingZoo rows from your UI

### Atari (`No module named 'multi_agent_ale_py'`)

PettingZoo Atari envs expect the **`multi-agent-ale-py`** package. It is **not** included in `requirements-optional-explore-envs.txt` by default because on **Windows** it **builds from source** (CMake + MSVC) and often breaks.

Common failures:

| Symptom | What to do |
|--------|------------|
| Path exceeds **260** characters | Short temp dir (below) or enable Win32 long paths. |
| CMake **`Could NOT find ZLIB`** | Install zlib into your Conda env and point CMake at it (below). |

**A — Conda (try first; often missing on Windows):**

```powershell
conda install -c conda-forge multi-agent-ale-py
```

If you see **`PackagesNotFoundError`**, conda-forge may not ship this package for **win-64** on your channel set — use **B** (pip) instead. When conda *does* install it, you can skip the MSVC/ZLIB/pip build path.

**B — Build from pip on Windows (Conda + MSVC Build Tools):**

1. Put pip’s temp path somewhere short (still recommended):

   ```powershell
   mkdir E:\t 2>$null   # or C:\t
   $env:TMP = "E:\t"
   $env:TEMP = "E:\t"
   ```

2. Install **zlib** and point CMake at Conda’s copy (this is what fixes **`Could NOT find ZLIB`**):

   ```powershell
   conda activate E:\ve\ml_gpu26   # or: conda activate ml_gpu26
   conda install -y -c conda-forge zlib cmake
   $pfx = Join-Path $env:CONDA_PREFIX "Library"
   $env:CMAKE_PREFIX_PATH = "$pfx;$env:CMAKE_PREFIX_PATH"
   $env:ZLIB_INCLUDE_DIR = Join-Path $pfx "include"
   $zlibLib = Get-ChildItem (Join-Path $pfx "lib") -Filter "*zlib*.lib" -ErrorAction SilentlyContinue | Select-Object -First 1
   if (-not $zlibLib) { $zlibLib = Get-ChildItem (Join-Path $pfx "lib") -Filter "z.lib" -ErrorAction SilentlyContinue | Select-Object -First 1 }
   if ($zlibLib) { $env:ZLIB_LIBRARY = $zlibLib.FullName }
   ```

   If **`ZLIB_LIBRARY`** is still empty, list libs and set it manually:

   ```powershell
   Get-ChildItem (Join-Path $env:CONDA_PREFIX "Library\lib") | Where-Object { $_.Name -match "zlib|z\.lib" }
   ```

3. Install (same PowerShell session as step 2 so the **`ZLIB_*`** variables are visible to CMake):

   ```powershell
   pip install multi-agent-ale-py --no-cache-dir --no-build-isolation
   ```

   **`--no-build-isolation`** avoids pip’s isolated build env sometimes ignoring your Conda prefix; if the install still fails, retry once without it after confirming **`ZLIB_LIBRARY`** is set.

If CMake still cannot find ZLIB, add **vcpkg** `zlib`, or use **WSL/Linux** for PettingZoo Atari.

**Other options:** skip Atari rows (MPE / butterfly / many classic envs still work), use **WSL/Linux**, or enable **long paths** in Windows.

After it installs, PettingZoo Atari preflight rows should improve.

### Atari — `function 'ALE_new' not found`

**`multi_agent_ale_py`** loads **`ale_c.dll`** next to the package and expects C exports such as **`ALE_new`**. If **`pip install ale-py`** is already satisfied but you still get this error, the problem is usually **not** missing Python packages.

**Common cause on Windows (after a from-source install):** CMake/MSVC produced an **`ale_c.dll`** that **loads** but **does not export** the ALE C API (empty export table). Then ctypes raises **`AttributeError: function 'ALE_new' not found`**. **`AutoROM`** will also crash on import for the same reason. Re-installing **`ale-py`** does not replace that DLL — it is bundled inside **`multi-agent-ale-py`**.

Quick check (optional): Visual Studio **dumpbin /exports** on  
`%CONDA_PREFIX%\Lib\site-packages\multi_agent_ale_py\ale_c.dll` — if you see almost no symbol names under exports, the build is unusable.

**Practical fixes:**

1. **WSL2 Ubuntu (recommended):** same repo, new venv, `pip install multi-agent-ale-py` (Linux wheels or builds typically export the API correctly). Run the app from WSL and open the UI from the browser.
2. **Skip PettingZoo Atari** on native Windows — MPE, butterfly, classic board/card (without Hanabi/OpenSpiel pain), etc. still work.
3. **Version bump (low odds on Windows):** `pip install -U multi-agent-ale-py` after a clean uninstall — only helps if a future release fixes Windows exports.

**Not the fix:** `pip install -U ale-py` alone — **`multi_agent_ale_py` does not use `ale-py`’s DLL** for these symbols.

### RLCard (`No module named 'rlcard'`)

```powershell
pip install rlcard
```

### Shimmy (`No module named 'shimmy'` — Gym compatibility wrappers)

```powershell
pip install shimmy
```

### Hanabi (`No module named 'pyspiel'` — `classic.hanabi_v5`)

PettingZoo’s Hanabi integration expects **OpenSpiel** (`import pyspiel`). The PyPI package is **`open_spiel`**, which **compiles a large C++ project** (needs **C++17**).

On **Windows**, `pip install open_spiel` commonly fails with errors like *A C++ compiler that supports c++17 must be installed* unless you install **Visual Studio Build Tools** (C++ workload), CMake, etc.—and it may still fail. **Practical approach:** ignore that Explore Envs row, or use **WSL/Linux** where the build is better supported.

Do **not** bundle `open_spiel` in a blind “install everything” one-liner on Windows.

### PyMunk – `sisl.waterworld_v4` (`No module named 'pymunk'`)

```powershell
pip install pymunk
```

---

## Consolidated install (everything from the lists above)

`docs/requirements-optional-explore-envs.txt` now lists **everything** in one place, including **MuJoCo** (`mujoco`, `gymnasium[mujoco]`), **highway-env**, **Box2D** (`gymnasium[box2d]`), plus robotics/shimmy/jax/PettingZoo extras.

```powershell
pip install -r docs/requirements-optional-explore-envs.txt
```

Equivalent to installing **`pip install -e ".[all_envs]"`** for the env stacks **plus** the extra catalog packages (robotics, shimmy, jax, flax, rlcard, pymunk). **`multi-agent-ale-py`** is intentionally omitted from that file (Windows build issues); install separately using the Atari section above if needed.

On **Windows**, install **SWIG** before `gymnasium[box2d]` will build (e.g. `conda install swig`).

Review before installing — **MuJoCo** and **JAX** downloads are large.

---

## File companion

See **`docs/requirements-optional-explore-envs.txt`** for the full pinned-style list.
