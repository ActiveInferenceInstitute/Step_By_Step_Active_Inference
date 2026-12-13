# Step-by-Step Active Inference documentation

| Start here | What you’ll find |
| --- | --- |
| [Project README](../README.md) | Read the course, run the first GNN model, or build the full bundle. |
| [Manuscript](manuscript/README.md) | The authored course, its reading order, and the Template build entry point. |
| [Contributing](development/contributing.md) | Add scenarios, change the course, and prepare a release. |
| [Local CI](development/local-ci.md) | Install the renderer, run the exact-commit gate, and read its receipts. |
| [GNN conformance](../.github/GNN.md) | Find the pinned GNN parser, authored models, and local conformance checks. |
| [Numerical parity](reproducibility/numerical-parity.md) | Recheck native results against the archived Octave and SPM runs or regenerate the reference witnesses. |

## How can a hint alter policy selection?

Find the hidden context and observation model in the
[explore or exploit example](manuscript/20_explore_exploit_model.md). Compare the
[policy update](manuscript/30_policy_inference.md) before and after a hint while
holding the policy prior fixed. Record whether the hint changes state belief, policy
precision or both.
