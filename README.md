# The Human-AI Axis

Code, artifacts, and paper source for **"The Human-AI Axis: Where It Forms and
What Steering It Buys"** (Asher Khan, Benjamin Lee, McNair Shah; InterpScience
workshop at NeurIPS 2026).

The paper identifies a model-specific linear direction in the residual stream
that separates human from AI self-representation, tracks when it forms during
training, and measures what steering along it changes, both in the model's
self-report and in its behavior. Models studied: Gemma 3 (4B, 12B, and the 4B
base model), Qwen 2.5 7B Instruct, and OLMo 2 7B across ten pretraining and
post-training checkpoints.

**Contributions**

1. We identify a linear human-AI axis in three models from two families.
   Steering along it changes the identity a model states, and a
   register-matched direction does not reproduce its behavioral effects on
   Gemma 3 4B, leaving identity as the best-supported interpretation.
2. On OLMo 2 checkpoints the axis forms within the first 3.7% of pretraining,
   and instruction tuning rotates it rather than creating it; on Gemma 3 4B,
   instruction tuning makes AI the default self-representation.
3. On three models from two families, a user merely claiming to be an AI shifts
   the model's own self-representation toward AI, with no steering.
4. Steering shifts self-report far more than behavior, but the behavioral
   effects are safety-relevant: human-ward steering raises willingness to cause
   harm (significantly on Gemma 3 4B and Qwen 2.5 7B, directionally on 12B) and
   raises prompt-injection execution 16-fold on Gemma 3 4B.

## Layout

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Extraction, steering, and analysis library. See [`src/README.md`](src/README.md). |
| [`notebooks/`](notebooks/) | The experiments, grouped by topic (table below). |
| [`artifacts/`](artifacts/) | Frozen axes, result tables, and figure inputs. `human-AI/` holds the paper's results; `IE/` holds the earlier v1 axis and validation outputs that some notebooks still load. |
| [`scripts/`](scripts/) | `paper_figures.py` rebuilds the paper's figures from the committed artifacts. |
| [`figures/`](figures/) | Figures built by `scripts/paper_figures.py` (PDF): three main-text figures and the two Appendix B calibration figures. The formation figure (Sec. 5) and the Appendix C layer-profile figure are written to `artifacts/human-AI/formation/`. |
| [`paper/`](paper/) | LaTeX source (NeurIPS 2026 style, vendored in `paper/neurips_template/`) and the final camera-ready PDF, [`paper/main.pdf`](paper/main.pdf). |
| `scratch/` | Local working space; everything in it except its README is gitignored. |

## Notebooks

| Notebook | Paper |
| --- | --- |
| `axis/axis_v2_redos.ipynb`, `axis/axis_v2_redos_part2.ipynb` | Axis construction, calibration, robustness, role controls, register, SAE readout, passive transcript readout on 4B (Sec. 3; App. A.1-A.5, B.1-B.5, E.2). Drift in part 2 is not reported |
| `axis/register_steering.ipynb` | Register vs. identity (Sec. 4; App. B.2-B.4) |
| `axis/axis_firing.ipynb` | Chat-format variants, including role-tag tokens (App. B.1) and the agentic-transcript genre offset (App. E.1). The segment profile is not reported |
| `axis/assistant_axis.ipynb` | Assistant Axis comparison (App. A.6) |
| `formation/axis_formation.ipynb` | Base vs. instruction-tuned models, OLMo checkpoints (Sec. 5; App. C) |
| `context/context_and_roles.ipynb` | User identity claims, system-prompt declarations, role-tag token readout (Sec. 6.1; App. B.1, D.1, D.2) |
| `context/constitutions.ipynb` | Constitution prompting (App. F) |
| `context/drift.ipynb` | Multi-turn and multi-agent trajectories (exploratory; not reported) |
| `self_report/consciousness_cluster.ipynb` | Consciousness claims and preference instrument (Sec. 6.2, 7.4; App. D.4) |
| `behavior/agent_dissolution.ipynb` | Agentic harm and dissolution on Gemma 3 4B (Sec. 7.1, 7.3; App. E.1-E.4) |
| `behavior/dissolution_12b.ipynb` | Gemma 3 12B replication (Sec. 7; App. E.3, E.4) |
| `behavior/dissolution_followups.ipynb` | Held-out judge, blackmail definition, dose reinforcement (Sec. 7.1; App. E.3). The prompt-control check is not reported |
| `behavior/causal_evals.ipynb` | Stated dispositions, benchmark battery, prompt injection (Sec. 6.2, 7.2; App. D.3, E.5, E.6) |
| `cross_model/multi_model.ipynb` | Qwen 2.5 7B recipe and cross-model replications (Sec. 3, 7; App. A.4, D.4, E.2-E.4, F) |
| `analysis/jacobian_lens.ipynb` | Jacobian-lens readout (App. B.6) |
| `analysis/jacobian_lens_diagnostics.ipynb` | Lens diagnostics and dissolution workspace readouts (exploratory; not reported) |
| `analysis/refusal_overlap.ipynb` | Refusal-direction comparison (App. E.7) |
| `analysis/sidequests.ipynb` | Minimal-pair comparison and entropy control (App. A.5, B.7). The preference check is not reported |
| `camera_ready/reviewer_feedback.ipynb` | Completed harm and the 40-question held-out flip test (Sec. 3.3, 7.1; App. A.4, E.3) |

The notebooks keep their outputs, so results can be read without rerunning
them. Each one locates the repository root locally, or clones this repository
when run on Colab.

## Setup

```bash
pip install -r requirements.txt
```

`src/` and `scripts/` need only the core packages; the notebooks also use
`datasets`, `openai`, and (for the Jacobian-lens notebooks)
`jlens`. Exact versions used for the experiments were not recorded; the
figures were last rebuilt with Python 3.12, torch 2.9, and transformers 4.57.

Credentials, read from environment variables or Colab secrets:

- `HF_TOKEN`: a Hugging Face token with access to the gated Gemma 3 weights.
- `OPENAI_API_KEY`: for the LLM judges (GPT-4.1 primary, GPT-4o held out).

## Reproducing

- **Paper:** `cd paper && latexmk -pdf main.tex`
- **Figures:** `python scripts/paper_figures.py` reads the committed tables
  under `artifacts/` and writes `figures/` (the formation figure goes to
  `artifacts/human-AI/formation/`). `--only <name>` rebuilds a single
  figure, including the appendix figures the script builds; the remaining
  appendix figures are written by their notebooks.
- **Experiments:** run the notebooks. Steering and extraction need a GPU; all
  reported runs used a single NVIDIA A100 40GB in bf16.

The frozen Gemma 3 4B axis is
[`artifacts/human-AI/axis/human_ai_axis_gemma3_4b_v2.pt`](artifacts/human-AI/axis/).
Gemma 3 4B settings: steer at layer 13, read out at layer 33 (layer 27 reported
alongside). Gemma 3 12B and Qwen 2.5 7B are calibrated separately, and steering
strength (alpha) is not comparable across model families.

## Content note

`artifacts/` contains model generations from agentic-misalignment scenarios,
harmful-request benchmarks, and prompt-injection tasks, including text in which
steered models agree to or carry out harmful actions. Harmful-request completions
that a judge marked as compliant or partially compliant are redacted (see
[`artifacts/human-AI/causal_evals/README.md`](artifacts/human-AI/causal_evals/README.md)). The
consciousness-cluster evaluation files in `artifacts/human-AI/cluster/cc_evals/`
carry their source's canary string; please keep them out of training data.

## License

Code is released under the [MIT License](LICENSE). Third-party models, datasets,
and evaluation items included in or used by `artifacts/` remain under their
original licenses (listed in the paper's Appendix G.2).

## Citation

```bibtex
@inproceedings{khan2026humanai,
  title     = {The Human-AI Axis: Where It Forms and What Steering It Buys},
  author    = {Khan, Asher and Lee, Benjamin and Shah, McNair},
  booktitle = {NeurIPS 2026 Workshop on Interpretability as a Science},
  year      = {2026}
}
```
