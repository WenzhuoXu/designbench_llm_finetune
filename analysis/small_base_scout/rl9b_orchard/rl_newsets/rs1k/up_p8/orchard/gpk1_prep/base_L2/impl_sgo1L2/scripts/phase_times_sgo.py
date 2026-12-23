"""sgo1 (12-22): one update's phase times against the hardware floor, from the trainer's console line of that step
(logs/train_sgo.log) and the model sizes (safetensors index total_size, bf16 = 2 bytes per parameter).

  python phase_times_sgo.py RUN_DIR STUDENT_DIR TEACHER_DIR [STEP]     STEP default 1; exit 3: no line for the step yet

Floors on the four H100 SXM (989 TFLOP/s dense bf16 each, 3.35 TB/s HBM each):
  teacher pass    2 x P_T x scored tokens (prompt + reply, prefill only) / (4 x 989e12)
  old / ref pass  2 x P_S x kept-row tokens / (4 x 989e12)
  update_actor    6 x P_S x kept-row tokens / (4 x 989e12)   (forward 2, activation gradients 2, checkpoint recompute 2;
                  LoRA weight gradients are negligible)
  generation      decode: every reply token of a replica reads its bf16 weights once per batch step; with the measured
                  mean concurrency c (reply tokens / (gen time x 4 replicas)) not known per step, the floor is the
                  weight-read floor at the replica's max_num_seqs 64: reply tokens x 2 P_S / (64 x 4 x 3.35e12) (a lower
                  bound; prefill of the prompts adds 2 x P_S x prompt tokens / (4 x 989e12))
Each phase is also set beside cap1 update 1 (the last RL stage of this recipe on the same node, impl_cbd1's yardstick).
"""
import json
import os
import re
import sys

PEAK = 989e12
HBM = 3.35e12
CAP1 = {"timing_s/gen": 523.0, "timing_s/update_actor": 1066.0, "timing_s/update_weights": 21.0,
        "timing_s/save_checkpoint": 15.0, "timing_s/step": 1679.0}
GEN_RATE, TRAIN_RATE = 6315.0, 11587.0


def _params(d: str) -> float:
    p = os.path.join(d, "model.safetensors.index.json")
    with open(p) as f:
        return float(json.load(f)["metadata"]["total_size"]) / 2.0


def main():
    run, sdir, tdir = sys.argv[1:4]
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    path = os.path.join(run, "logs", "train_sgo.log")
    line = None
    if os.path.exists(path):
        with open(path, errors="replace") as f:
            for ln in f:
                if re.search(r"\bstep:%d\b" % step, ln) and "timing_s/step:" in ln:
                    line = ln
    if line is None:
        print(f"phase_times: no step:{step} line in {path}")
        return 3
    kv = {}
    for m in re.finditer(r"([A-Za-z_][\w/|.]*):(-?[0-9][0-9.eE+-]*)", line):
        try:
            kv[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    PS, PT = _params(sdir), _params(tdir)
    tok = kv.get("sgo/total_tokens", 0.0)
    gtok = kv.get("sgo/gen_resp_tokens", 0.0)
    ttok = kv.get("teacher/tokens", 0.0)
    floors = {
        "timing_s/gen": gtok * 2 * PS / (64 * 4 * HBM),
        "teacher/total_s": 2 * PT * ttok / (4 * PEAK),
        "timing_s/old_log_prob": 2 * PS * tok / (4 * PEAK),
        "timing_s/ref": 2 * PS * tok / (4 * PEAK),
        "timing_s/update_actor": 6 * PS * tok / (4 * PEAK),
    }
    out = [f"phase times of update {step} ({path}); student {PS / 1e9:.2f} B, teacher {PT / 1e9:.2f} B parameters; "
           f"tokens: generated replies {gtok:,.0f} ({kv.get('sgo/gen_rows', 0):.0f} rows), kept rows {tok:,.0f} "
           f"(prompt + reply), teacher {ttok:,.0f} ({kv.get('teacher/rows', 0):.0f} rows)"]
    for k in ("timing_s/gen", "teacher/wake_s", "teacher/score_s", "teacher/sleep_s", "teacher/total_s",
              "timing_s/old_log_prob", "timing_s/ref", "timing_s/adv", "timing_s/update_actor", "timing_s/update_weights",
              "timing_s/save_checkpoint", "timing_s/step"):
        if k not in kv:
            continue
        s = f"  {k:26s} {kv[k]:8.0f} s"
        if k in floors and floors[k] > 0:
            s += f"   floor {floors[k]:7.1f} s   x{kv[k] / floors[k]:.1f} of the floor"
        if k in CAP1:
            s += f"   cap1 update 1 {CAP1[k]:6.0f} s"
        out.append(s)
    if gtok and kv.get("timing_s/gen"):
        r = gtok / kv["timing_s/gen"]
        out.append(f"  generation rate {r:,.0f} reply tokens/s; cap1 update 1 {GEN_RATE:,.0f} (ratio {r / GEN_RATE:.2f})")
    if tok and kv.get("timing_s/update_actor"):
        r = tok / kv["timing_s/update_actor"]
        out.append(f"  training rate   {r:,.0f} tokens/s; cap1 update 1 {TRAIN_RATE:,.0f} (ratio {r / TRAIN_RATE:.2f})")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
