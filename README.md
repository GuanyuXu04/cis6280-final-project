# CIS 6280 final project: closed-loop subgoals from estimated state

<p align="center">
  <img src="docs/agent_demo.gif" width="480" alt="Our agent stacking four boxes; top: the two wrist cameras, bottom: the subgoal it chose" />
</p>


Our agent stacks the four boxes from the two wrist-camera frames only. Every 0.5 s block it
1. estimates 26 named state quantities from the pixels and the world-model latent (which box is in the hand, hand-to-box
   offsets, finger closure, tipped or fallen boxes, ...);
2. runs a fixed rule on those estimates to pick the next stage and box (descend, close, lift, carry, lower, release,
   retreat, return), with 2-block confirmation before a lift or a release;
3. turns that decision into a goal latent with a class-conditioned regressor;
4. samples 16 action chunks from our **goal-conditioned** diffusion-forcing policy and ranks them with the course's
   frozen world model against that goal.

The estimators and the regressor were trained on rollouts of a privileged rule oracle and fine-tuned for one DAgger round on the agent's own rollouts. The report (method, results, ablations, the command behind every number) is submitted separately; the scripts that compute its numbers from `results/` are in `scripts/`.

| Validation (300 scenes x seeds 0 2 3) | Mean boxes |
|---|---|
| Course baseline, one sample, no goal | 1.27 |
| Course baseline planner, every-80 subgoals | 1.41 |
| **Ours** (course evaluator) | `python scripts/summarize_results.py results/val` |

## Reproduce

```bash
bash scripts/setup.sh                       # environment and hand assets (course script)
export MUJOCO_GL=egl
# course world model (unchanged) and our two weight files
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints
hf download xuguanyu04/cis6280-final-project-model policy.pt state.pt --local-dir checkpoints/final
bash scripts/run_official.sh                # validation: results/val/*.json, one per seed (1 GPU)
bash scripts/run_heldout.sh <scene arguments of the course's held-out command>
```

- `checkpoints/final/policy.pt`: goal-conditioned policy (`training/train_policy_gc.py`, course data only).
- `checkpoints/final/state.pt`: self-contained state-estimation bundle (pixel and latent estimators, subgoal regressor, calibrated hand postures, fixed robot constants). The agent loads nothing else.
- `assignment/training/planning/evaluate_official.py` is the course's `evaluate.py` with one addition, `--kind state`. Compare it with the course file to see that scenes, seeds, horizon, target count and metric are unchanged.
- `assignment/training/planning/evaluate.py` is our batched development evaluator (many episodes share one GPU batch; same scenes, seeds and metric). The ablations in the report were run with it; `results/dev/` holds their per-episode outcomes and arguments.
- The agent is `StateSubgoalAgent` in `assignment/training/planning/agent.py`; the deployed rule and estimators are in `assignment/training/subgoal/state_deploy.py`. `tests/test_state_deploy.py` checks that the agent runs with every MuJoCo model, data and renderer constructor disabled.

## Report numbers

```bash
python scripts/analyze_runs.py --lab <checkout with planning_eval/ run folders>  # results/analysis.json
python scripts/dagger_offline.py --lab <checkout with the data and bundles>      # results/dagger_offline.json
python scripts/make_numbers.py --report <report folder>                         # numbers.tex and fig/ for the report
```

## Training

The two weight files come from this pipeline (modules under `assignment/training/`). The simulator state is used here
only, to make training labels. Every trainer writes a readable `train.log` and TensorBoard curves to its output folder.

1. **Goal-conditioned policy** (`training/train_policy_gc.py`): the course demonstration data, with goals taken from
   later frames of the same episode.
2. **Teacher data**: a rule that reads the simulator state drives the policy on 3,000 train-split scenes
   (`planning/evaluate.py --kind rule`); each block's latents, state labels and the rule's decision are saved and
   packed (`subgoal/pack.py`).
3. **State estimators and subgoal regressor** on that data: latent probes (`subgoal/state_probes.py`), the pixel model
   (`subgoal/state_pixels.py`) and the class-conditioned regressor (`subgoal/train_subgoal.py`).
4. **One DAgger round**: the agent itself drives on 1,000 new train-split scenes while the rule only labels
   (`--kind state --rule-labels`); the three learned parts are fine-tuned on both data sets, the new data being half
   of every batch.
5. **Bundle** (`subgoal/state_deploy.py export`): everything the agent needs, in `checkpoints/final/state.pt`.

The validation scenes are never used for training. The full commands with all arguments are in the report.

---


## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
