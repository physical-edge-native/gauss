# Learning a gait from scratch, and why a split controller may not

Date: 2026-12-05. Issue: #25. Research note written by an AI assistant (Claude Code) in a scheduled night run.
It summarises published work as described in the papers' abstracts and main results, checked against the papers'
listings (arXiv, proceedings). Nothing here was rerun. It does not change the design records; the decision it
informs is the open maintainer question on #25.

## Why this note

At erg's size, gauss's central form learns to walk from scratch (5 of 5 seeds reach Q), but the neighbours-only
split form settles at the error of a robot that stands still, at widths 16 and 32. Eight diagnostics did not change
that: entropy bonus 0, fixed learning rate, smaller initial noise, same-step messages, `feet_air_time` weight 0,
a 4× larger command signal, and checks of the message entropy and of the critic, which is the same in both forms
(#25, #63). erg met the same standing-still optimum in both of its forms until it gave both a trot base gait from
per-leg phase clocks (erg pilot 5). This note collects what published work says about (1) how learned legged
controllers get their gait rhythm, and (2) why agents that share one reward can settle on doing nothing.

## 1. Where the rhythm of a learned gait comes from

**No explicit rhythm, reward shaping only.** Rudin, Hoeller, Reist, Hutter (2022), "Learning to Walk in Minutes
Using Massively Parallel Deep Reinforcement Learning", CoRL 2022 (arXiv:2109.11978). The legged_gym task that
gauss's reward follows: no gait clock, a reward for long foot air time, and thousands of parallel environments.
- For gauss: this is the setting in which a single central policy finds a gait by itself, as gauss's central
  form does on erg's body. It does not test a split policy.

**A trajectory generator that the policy modulates.** Iscen, Caluwaerts, Tan, Zhang, Coumans, Sindhwani,
Vanhoucke (2018), "Policies Modulating Trajectory Generators", CoRL 2018, PMLR 87: 916–926 (arXiv:1910.02812).
A learned policy adjusts the parameters of a predefined periodic gait generator and adds corrections, instead of
producing joint commands from nothing. A linear policy learned speed-controlled quadruped walking in under 1,000
rollouts and transferred to a real robot.
- For gauss: the same idea as erg's pilot-5 base gait. The rhythm is given, and learning shapes it. This is
  option 3 in the maintainer question on #25.

The ANYmal work of Lee, Hwangbo, Wellhausen, Koltun, Hutter (2020), "Learning quadrupedal locomotion over
challenging terrain", *Science Robotics* 5(47), uses a related periodic foot-trajectory generator with
per-leg phases. It is cited here as a second instance of the pattern; this note did not re-read its details.

**Coupled oscillators inside the learned controller.** Bellegarda and Ijspeert (2022), "CPG-RL: Learning Central
Pattern Generators for Quadruped Locomotion", *IEEE Robotics and Automation Letters* 7(4): 12547–12554,
doi:10.1109/LRA.2022.3218167 (arXiv:2211.00458). The policy sets each leg oscillator's amplitude and frequency,
and the oscillators keep the legs in rhythm. Trained in simulation and run on a Unitree A1. The observation can be
as small as contact booleans plus the oscillator states.
- For gauss: one oscillator per leg is naturally a split structure. If each leg had its own phase, coupled to its
  neighbours' phases through messages, that would keep gauss's neighbours-only structure. But it adds a rhythm the
  task does not have now, so it falls under the same decision as a gait clock.

**Periodic rewards instead of a periodic action.** Siekmann, Godse, Fern, Hurst (2021), "Sim-to-Real Learning of
All Common Bipedal Gaits via Periodic Reward Composition", ICRA 2021: 7309–7315 (arXiv:2011.01387). A clock enters
the reward (and the observation), as probabilistic periodic costs on foot forces and velocities; no reference
trajectories. Standing, walking, hopping, running and skipping on Cassie, with transitions between them.
- For gauss: a middle way between "no rhythm at all" and "a fixed base gait". The policy still finds its own
  motions, but the clock tells every leg when it is in swing or stance. This is close to option 2 in the
  maintainer question (a gait clock as an input), and would be its natural next step if the clock helps.

## 2. Shared reward, many agents: settling on doing nothing

**The lazy-agent problem.** Sunehag et al. (2017), "Value-Decomposition Networks For Cooperative Multi-Agent
Learning" (arXiv:1706.05296), describe how, under partial observability and one shared reward, learning can stall
when an agent becomes inactive: it is paid for the others' behaviour, and its own exploration is hard to credit.
Later work (for example Pina et al., AAMAS 2023, arXiv:2303.14227) estimates each agent's contribution to detect
such agents.
- For gauss: the split form's four leg controllers share one reward and each sees only its own leg plus two
  neighbours' messages. Standing still is a stable joint choice: a single leg that starts stepping, while the
  other three stand, mostly makes the body sway and loses tracking reward, so no single leg's exploration pays
  until the legs move together. A shared phase (section 1) is one way out of this. A factorised or per-leg
  credit is another, but gauss's split form already uses a whole-body critic, which the diagnostics showed is
  not the difference.

**Decentralized can also be easier.** The earlier note
([prior work](2026-11-27-prior-work-split-control.md)) records Schilling et al. (2021), who found decentralized
leg controllers *more* robust to learn on a simulated four-legged agent. Two differences from gauss's erg-size
setting may matter: their agent is the MuJoCo "Ant" (a large, statically stable body with wide legs), while erg's
robot is small, with commands of at most 0.23 m/s (Froude number about 0.036; see
[dynamic similarity](2026-11-30-dynamic-similarity-across-sizes.md)), where standing still already earns much of
the tracking reward. Whether the split form fails at A2 and Go2 sizes too is an open question that gauss's later
stages will answer.

## What this means for the maintainer question on #25

| Option on #25 | What the literature says |
|---|---|
| 1. Keep the task, record "split does not learn a gait from scratch at erg's size" | Consistent with the lazy-agent picture: a shared reward and local views make "all legs stand" a stable outcome. Recording it is a real finding, not only a failure. |
| 2. A gait clock as a diagnostic input | Periodic-reward and CPG work show a shared phase is what makes coordinated stepping easy to find. If the clock frees the split form, the missing shared timing is the cause. |
| 3. A base gait with learned corrections for both forms | PMTG and erg's pilot 5: it works, but the comparison then measures corrections to a given rhythm, not learning to walk. |

## Not yet read

- Whether any work trains per-leg controllers on a real small quadruped with learned messages and no clock.
- Work on symmetry or phase-coupling rewards that coordinate legs without an explicit clock.
