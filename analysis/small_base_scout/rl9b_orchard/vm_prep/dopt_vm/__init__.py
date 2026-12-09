"""dopt_vm: training-only value model V_F, one common design, one instance per family (coordinator 12-09;
analysis/b27_eval_20261207/PLAN_value_model_20261209.md part (A) + decisions 1-4).

Scope: method and data only.

Modules
  state.py    state extractor: design-variable tokens (DesignEnv.vector_space / to_vector), constraint tokens and a
              global token of one held state; per-decision reward and call weight. Harness side: bundle python
              (numpy, scipy, the dopt harness). No witness is read.
  extract.py  CPU slurm job: runs state.py over the stored train-problem episodes and the logged cap1-cap3 sessions,
              writes one npz of states and target rows per family.
  model.py    torch: the Set Transformer value model (masked mean-pool + MLP fallback, same inputs / heads / target),
              the training step shared by the fit and the per-update refresh, save / load / score.
  fit.py      GPU job: stage-1 fit (all sources, MC + n-step TD with an EMA target copy), stage-2 fine-tune on
              source = rl, out-of-fold calibration alpha_{F,phase}, fit report.
The actor never sees the model.
"""
