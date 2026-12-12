---
tags:
- robotics
- world-model
- manipulation
---

# CIS 6280 final project: closed-loop subgoals from estimated state (weights)

Weights of our agent for the CIS 6280 four-box stacking task (Training track). Code, commands and report:
https://github.com/GuanyuXu04/cis6280-final-project

| File | What |
|---|---|
| `policy.pt` | goal-conditioned diffusion-forcing policy (course architecture plus a goal token; trained on the course demonstration data only) |
| `state.pt` | self-contained state-estimation bundle (schema `state-deploy-v2`): pixel and latent state estimators, the class-conditioned subgoal regressor, calibrated hand postures and fixed robot constants |

The world model is the course's, unchanged (`YongYong/cis6280-stack-world-models-v2`, `jepa/smwm-c3/model.pt`).

## Use

```bash
git clone https://github.com/GuanyuXu04/cis6280-final-project.git && cd cis6280-final-project
bash scripts/setup.sh
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints
hf download xuguanyu04/cis6280-final-project-model policy.pt state.pt --local-dir checkpoints/final
bash scripts/run_official.sh      # 300 validation scenes x seeds 0 2 3 with the course evaluator
```

At test time the agent reads only the two wrist-camera frames. It builds, steps and reads no simulator.

## Training data and privileged information

- `policy.pt`: the course demonstration data, with hindsight goals from the same episode.
- `state.pt`: labels from the simulator state of 3,000 rollouts of a privileged rule oracle and 1,000 rollouts of the
  agent itself (one DAgger round), all on train-split scenes. The validation scenes were not used for training.
