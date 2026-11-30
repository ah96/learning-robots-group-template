# rosi_rescue — your group's brain for ROSI

Starter code for the *ROSI: Flatland Rescue* project. It works end to end on day one
(train → watch → deploy → measure) and is deliberately simple, so that every
improvement you make is visible in the numbers. It is now **your** package: change it,
extend it, and keep it in Git. Replace this README with your own before the final
submission (how to train, run and test; steps and wall-clock time per model).

## What is where

```
rosi_rescue/
├── rosi_rescue/
│   ├── learning/              runs without ROS, in the Dojo
│   │   ├── encoder.py         what ROSI perceives (raw observation -> network input)
│   │   ├── reward.py          what ROSI wants (training only)
│   │   ├── training_env.py    Dojo + encoder + reward -> environment for Stable-Baselines3
│   │   ├── policy.py          load a model together with its encoder
│   │   ├── train.py           ros2 run rosi_rescue train --config config/l1.yaml --seed 1
│   │   └── evaluate.py        ros2 run rosi_rescue evaluate --model ... --gif gifs/
│   └── ros/                   ROSI in the Field
│       ├── conversions.py     ROS messages -> the Dojo's observation dict
│       └── brain_node.py      the rosi_brain node (10 Hz on sim time)
├── config/                    l1.yaml, l2.yaml, l3.yaml: one file per experiment
├── launch/brain.launch.py     ros2 launch rosi_rescue brain.launch.py model:=models/L1/best_model.zip
├── models/                    the models you submit: L1/, L2/, L3/ (see models/README.md)
├── test/                      unit tests (encoder, reward, conversions); add your own
├── .gitignore                 keeps runs/, build/ etc. out of Git
└── LICENSE                    Apache License 2.0, as named in package.xml
```

| File | You change it for | Graded in |
|---|---|---|
| `learning/encoder.py` | better observations: sectors, memory, beacon and camera features | mid-term, final |
| `learning/reward.py` | better rewards: shortest-path progress, safety margins, L3 search | mid-term, final |
| `config/*.yaml` | every experiment (copy, rename, change one thing) | mid-term, final |
| `ros/brain_node.py` | the safety stop (TODO), and anything the Field needs | mid-term (readiness check), final |
| `ros/conversions.py` | only if you add new inputs | — |
| `test/` | tests that catch real bugs | Proposal (tag `proposal`: unit tests for the starter encoder and reward), final (`launch_test`, robustness test) |
| `models/` | your final models per level | Scrimmage, final (Rescue Cup) |

Usually you do **not** need to change `training_env.py`, `policy.py`, `train.py` or
`evaluate.py`. The algorithm is fixed: PPO.

## Typical loop

```bash
ros2 run rosi_rescue train --config config/l1.yaml --seed 1          # train (repeat with --seed 2, 3)
ros2 run rosi_rescue evaluate --model runs/l1_s1/best_model.zip --gif gifs/   # look at it
ros2 launch rosi2d_arena field.launch.py                             # the Field ...
ros2 launch rosi_rescue brain.launch.py model:=runs/l1_s1/best_model.zip     # ... with your brain
ros2 run rosi2d_arena readiness_check --model runs/l1_s1/best_model.zip      # will the grader accept it?
ros2 launch rosi2d_arena referee.launch.py level:=L1 episodes:=100 out_dir:=results/l1_run1   # official numbers
python -m pytest test -q
```

## Git and GitHub

Your group keeps this package in one private GitHub repository, created from the template repository of the
course. You hand in code as the tags `proposal`, `midterm`, `scrimmage` and `final`. The *Git and GitHub
Tutorial* on Moodle explains every step: creating the repository, adding your teammates and the lecturers, the
daily workflow, and the tags.

`runs/` is ignored on purpose (large). `models/` and `results/` are committed, because they are part of what
you hand in.
