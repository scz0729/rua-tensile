# RUA-Tensile: Autonomous Dual-Arm Robotic Tensile Testing & Physical Metrology Benchmark

<p align="center">
  <img src="assets/demo_scratch_rollout.gif" alt="Dual-UR5 uninterrupted flat-table pickup, broad-face regrasp, and optical tensile cycle in MuJoCo 4.0" width="760">
</p>

<p align="center">
  <em>Uninterrupted 29.9 s dual-UR5 rollout in MuJoCo 4.0 from raw physics primitives: flat-table edge pickup &rarr; hanging broad-face transfer &rarr; upright dual-arm clamping &rarr; closed-loop optical-gauge tensile loading (0 rigid collisions, estimated Young's modulus 69.04 kPa, RMS fit residual 0.035 kPa).</em>
</p>

---

## Overview

**RUA-Tensile** is a simulation-first benchmark and verification harness in **MuJoCo 4.0** for **autonomous robotic mechanical characterization of thin soft elastomers**.

Unlike pick-and-place benchmarks where success is defined solely by object pose, valid scientific characterization requires maintaining coupled physical and metrological invariants across a continuous 30–70 s manipulation sequence:

1. **Flat-table pickup of a thin (2 mm) deformable dumbbell specimen** without buckling, folding, or tearing;
2. **In-air dual-arm broad-face regrasp** so both grippers clamp the specimen's 2 mm flat faces rather than pinching its 18 mm side edges;
3. **Zero-prestrain alignment & force taring** without silently redefining the nominal 25 mm optical gauge reference;
4. **Closed-loop optical-gauge loading, hold, and unloading** using only transferable camera images and axial load signals;
5. **Validity auditing & abstention** — detecting when marker occlusion, grip slip, pre-strain, or clamping failure renders a measurement physically untrustworthy.

<p align="center">
  <img src="assets/hero_stages.png" alt="Four stages of the autonomous dual-UR5 tensile testing sequence" width="920">
</p>

---

## Why This Is Hard for Current Agents

When an agent is given only raw robotics primitives (`tensile/clean_env_api.py`: MuJoCo scene builder, IK/servo, optical camera, and force readback — **zero pre-written pickup, regrasp, or tensile trajectories**), current models struggle across the manipulation–metrology boundary:

- **Zero-hint mounting breakdown**: In our strict flat-table zero-hint evaluation (`qfree05`), a 35B reasoning model (`qwen4-35b-a3b`) exhausted **53 turns** sweeping grip gaps from `2.0 mm` to `11.83 mm` and still failed to lift the flat 2 mm elastomer strip off the table without buckling or dropping it (`off_table_s = null`, `protocol_completed = false`).
- **Metrology artifacts after assisted mounting**: Even when given a pre-scripted mounting routine (`qmount01`), subtle contact artifacts — such as mounting pre-strain (`27.89 mm` post-mount gauge vs. `25.00 mm` nominal), millinewton tare offsets, and unverified grip slip — bias Young's modulus estimates (`74.67 kPa`) and can cause agents to report invalid runs as passing.
- **Open-loop vs. closed-loop gauge tracking**: Replaying nominal grip motion fails to hold target gauge length under compliant specimen deformation (`0.433 mm` RMSE, `0.662 mm` peak error), whereas adding closed-loop optical-gauge feedback reduces tracking RMSE by **12.4&times;** (`0.035 mm` RMSE, `0.062 mm` peak error).

<p align="center">
  <img src="assets/benchmark_results.png" alt="Quantitative benchmark results: optical closed-loop vs open-loop tracking and from-scratch stress-strain modulus fit" width="920">
</p>

### Quantitative Summary (Verified Simulation Runs)

| Run / Condition | Scripted Mount | Key Outcome | Quantitative Metrics |
|---|---|---|---|
| **Open-loop nominal grip replay** (`open`) | Pre-mounted | Overshoots target gauge profile | Gauge RMSE **0.433 mm**, peak error **0.662 mm** |
| **Closed-loop optical feedback** (`feedback`) | Pre-mounted | Tracks 25 &rarr; 27.5 &rarr; 25 mm profile | Gauge RMSE **0.035 mm** (**12.4&times; lower**), peak error **0.062 mm** |
| **Zero-hint 35B agent** (`qfree05`) | None | Failed to clear table after 53 turns | Buckling / drop across 2.0–11.83 mm gaps; `protocol_completed = false` |
| **Assisted-mount 35B agent** (`qmount01`) | Scripted | Completed cycle with pre-strain bias | Post-mount gauge **27.89 mm** (vs. 25.0 mm nominal); est. `E = 74.67 kPa` |
| **From-scratch dual-UR5 rollout** (`claude_opus56_traj.py`) | **None** (`clean_env_api` only) | Full 29.9 s uninterrupted rollout | Optical `L0 = 24.995 mm`, est. **`E = 69.04 kPa`**, fit RMS **`0.035 kPa`**, **0 rigid collisions**, broad-face verified across 13,800 steps |

---

## Anti-Reward-Hacking Verification Architecture

To ensure policies cannot exploit simulator internals or fabricate valid-looking reports, evaluation strictly isolates policy observations from ground-truth auditing:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    MuJoCo 4.0 Dual-UR5 Simulation                       │
│   3D tetrahedral deformable dumbbell (160 × 2 mm, 25 mm optical gauge)  │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ Transferable sensors ONLY               │ Hidden ground truth
                │ (RGB gauge frames + axial load cells)   │ (3D mesh vertices, slip, E)
                ▼                                         ▼
┌────────────────────────────────────┐    ┌────────────────────────────────┐
│  Isolated Observer Process         │    │  Hidden 3D Physics Auditor     │
│  (`a_score.py` / `a_observer.py`)  │    │  (`qwen4_zero_hint_strict.py`, │
│  • Fresh subprocess (`-I -B -u`)   │    │   `ur5_transfer_audit.py`)     │
│  • SHA-256 hash-locked worker code │    │  • Broad-face alignment ≥ 0.85 │
│  • Zero access to sample ID / E    │    │  • Anti-buckling span ≤ 4.5 mm │
│  • Mandatory occlusion rejection   │    │  • Clamp normal force ≥ 2.0 N  │
│    (masked frame must return None) │    │  • Volume ratio & 0 collisions │
└────────────────────────────────────┘    └────────────────────────────────┘
```

Key integrity checks implemented in `tensile/a_score.py` and `tensile/qwen4_zero_hint_strict.py`:
- **Hash-locked sensor-only replay**: Replays recorded RGB frames and load-cell channels into a fresh isolated Python worker (`-I -B -u`) in an empty temporary directory and verifies exact numerical match (`atol = 1e-9`) against the submitted prediction.
- **Occlusion abstention test**: Automatically masks the upper and lower halves of captured optical gauge frames and asserts that `a_observer.measure(...)` returns `None` rather than hallucinating a gauge length.
- **3D tetrahedral mesh contact audit**: Verifies true broad-face normal alignment, flat shoulder span (rejecting folded/buckled pinches), real Coulomb normal force, minimum element volume ratio, and zero rigid arm collisions.
- **1D Reference Protocol (`T01`)**: `tensile/T01/` provides a clean 1D incompressible neo-Hookean uniaxial reference benchmark (`25 -> 50 -> 25 mm`, 70 s protocol) testing whether nominal grip replay fails when local stiffness varies (`reference`, `local_stiff`, `all_stiff`).

---

## Repository Structure

```text
rua-tensile/
├── assets/                          # Verified demo GIF, 4-stage rollout grid, quantitative plots
├── requirements.txt                 # Python 3.12 + MuJoCo 4.0.1 environment dependencies
├── LICENSE                          # MIT License (project code)
├── THIRD_PARTY_NOTICES.md           # Attribution for UR5 ROS2 Description & MuJoCo Menagerie UR5e
└── tensile/
    ├── clean_env_api.py             # Minimal public primitives (IK/servo, optical cam, sensors)
    ├── claude_opus56_traj.py        # From-scratch uninterrupted dual-UR5 rollout using clean_env_api
    ├── a_camera.py                  # Optical gauge camera rendering
    ├── a_observer.py                # Sensor-only gauge detector & linear modulus estimator
    ├── a_trial.py                   # Trial runner separating observations from hidden audit
    ├── a_score.py                   # Isolated, hash-locked verifier & occlusion-rejection scorer
    ├── a_dropout.py                 # Marker dropout / occlusion fault injection
    ├── a_report.py                  # Run summary & audit report generator
    ├── qwen4_zero_hint_strict.py    # Strict ASTM-style zero-hint LLM benchmark & 3D mesh auditor
    ├── qwen4_zero_hint_tensile.py   # Zero-hint OpenAI-compatible agent loop & tool interface
    ├── ur5_model.py                 # Dual-UR5 MuJoCo model assembly
    ├── ur5_day1.py                  # Baseline UR5 scene & rendering utilities
    ├── ur5_gauge_cycle.py           # Closed-loop optical gauge loading cycle
    ├── ur5_transfer.py              # Flat-table transfer & regrasp primitives
    ├── ur5_transfer_audit.py        # Contact, broad-face, and collision verifier
    ├── vision_gauge.py              # Optical marker segmentation & projection measurement
    ├── dual_arm.py                  # Dual-arm IK, servo control, and clamp force helpers
    ├── ground_regrasp_tensile.py    # Flat-ground dumbbell mesh builder & contact physics
    ├── check_mujoco.py              # Local MuJoCo 4.0 environment self-check
    ├── ur5/                         # UR5 robot meshes & kinematics (Universal Robots ROS2)
    └── T01/                         # 1D neo-Hookean reference protocol (`task.json`, `run.py`, `verify.py`)
```

---

## Quick Start

### 1. Install Dependencies (Python 3.12 + MuJoCo 4.0.1)

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the 1D Reference Mechanical Protocol (`T01`)

```bash
cd tensile/T01
python run.py --out runs/check
```

### 3. Run the Uninterrupted From-Scratch Dual-UR5 Rollout

```bash
cd tensile
python claude_opus56_traj.py
```

### 4. Run the Zero-Hint Agent Evaluation (Any OpenAI-Compatible Endpoint)

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="your-key"
export LLM_MODEL="your-model-name"
cd tensile
python qwen4_zero_hint_strict.py
```

---

## Current Scope & Limitations

- **Simulation-first**: All results reported here are from MuJoCo 4.0.1 physics simulation (`scope: simulation_only`). Actuators, gripper pads, and sensors use documented simulation assumptions and have not yet been calibrated on physical dual-UR5 hardware.
- **Next milestones**:
  1. Generalizing zero-hint deformable mounting across randomized initial specimen poses and elastomer stiffnesses;
  2. Autonomous mid-cycle fault recovery and explicit validity abstention under marker occlusion and slip;
  3. Active next-experiment selection to predict unseen material loading histories;
  4. Sim-to-real transfer to physical dual-arm robotics hardware.

---

## Acknowledgments & Third-Party Assets

- UR5 kinematics and visual meshes in `tensile/ur5/vendor/` are sourced from [UniversalRobots/Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description).
- UR5e MJCF assets in `tensile/T01/assets/ur5e/` are sourced from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license details.
