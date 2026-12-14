"""P7 fallback, reference policy = the frozen SFT adapter (design_v2.md section 9.4 (iii), 9.5 item 1).

Scope: method and data only.

Imported in every worker through actor_rollout_ref.model.external_lib=dopt_rl.ref_adapter (pair mode
only). HFModelConfig.__post_init__ imports external_lib (verl/workers/config/model.py:149), which runs
in ActorRolloutRefWorker.init_model (verl/workers/engine_workers.py:576) before the FSDP engine is
built, so the patch below is in place when the LoRA module is constructed.

What it changes in verl.workers.engine.fsdp.transformer_impl.FSDPEngine:
  _build_lora_module  after veRL loads the SFT export as the trainable adapter 'default'
                      (PeftModel.from_pretrained(..., is_trainable=True), transformer_impl.py:343-360),
                      the same export is loaded a second time as adapter 'ref' (is_trainable=False).
                      'default' stays active. Both adapters are sharded inside each FSDP2 layer unit
                      and follow veRL's own load path.
  disable_adapter     the only adapter switch veRL calls (engine_workers.py infer_batch, when the
                      batch carries no_lora_adapter=True, i.e. the reference pass) now switches to
                      'ref' for the no-grad pass and back to 'default' afterwards, instead of turning
                      the adapter off (which would give the raw base).
Grad flags are reset right after every switch (PEFT's set_adapter flips requires_grad), so FSDP2
never sees requires_grad change between forwards and 'ref' never receives a gradient (pref1 did the
same, llm_finetune/rl_dataxp/trainer.py:797-800, 837-842). 'ref' is never synced to vLLM:
merged_lora_context merges only the active adapter ('default' at sync time) and
normalize_peft_param_name drops every lora_ key (verl/utils/fsdp_utils.py). The LoRA-only save keeps
every lora_ key, so 'ref' is saved and restored too (load strict=False).

lora_rank must stay > 0 (transformer_impl.py:162). The SFT adapter has no dropout (recipe_v2), so
eval and train forwards compute the same function.
"""

from __future__ import annotations

import contextlib

from verl.workers.engine.fsdp import transformer_impl as T

REF = "ref"
DEFAULT = "default"


def _activate(module, name: str) -> None:
    from peft.tuners.lora import LoraLayer
    for m in module.modules():
        if isinstance(m, LoraLayer):
            m.set_adapter(name)                                  # PEFT also flips requires_grad here
    for n, p in module.named_parameters():                       # keep grad flags fixed at every forward
        if "lora_" in n:
            p.requires_grad_(f".{DEFAULT}." in n)


if not getattr(T.FSDPEngine, "_dopt_ref_patched", False):
    _orig_build_lora_module = T.FSDPEngine._build_lora_module

    def _build_lora_module(self, module):
        module = _orig_build_lora_module(self, module)          # 'default', is_trainable=True
        path = getattr(self.model_config, "lora_adapter_path", None)
        if path is None:
            raise RuntimeError("dopt_rl.ref_adapter needs actor_rollout_ref.model.lora_adapter_path (the SFT export)")
        from verl.utils.fs import copy_to_local
        local = copy_to_local(path, use_shm=getattr(self.model_config, "use_shm", False))
        # dtype: _build_module casts the base to model_dtype (fp32) before _build_lora_module
        #   (transformer_impl.py:336-337, 598-603), and _build_lora_module does no cast on the from_pretrained
        #   branch (343-360). PEFT's from_pretrained creates 'default' and then calls this same load_adapter; a
        #   new name goes through add_adapter -> inject_adapter (layers in the base weight's dtype) and
        #   _cast_adapter_dtype(autocast_adapter_dtype=True: bf16 -> fp32), so 'ref' gets 'default''s path and dtype.
        #   veRL reads only peft_config["default"] (transformer_impl.py:1005), so 'ref''s task_type is never used.
        module.load_adapter(local, adapter_name=REF, is_trainable=False)
        _activate(module, DEFAULT)
        return module

    @contextlib.contextmanager
    def _ref_ctx(self):
        _activate(self.module, REF)
        try:
            yield
        finally:
            _activate(self.module, DEFAULT)

    T.FSDPEngine._build_lora_module = _build_lora_module
    T.FSDPEngine.disable_adapter = _ref_ctx        # FSDPEngineWithLMHead overrides neither (transformer_impl.py:1153-1614)
    T.FSDPEngine._dopt_ref_patched = True
