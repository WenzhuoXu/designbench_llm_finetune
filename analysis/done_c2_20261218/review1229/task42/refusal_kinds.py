"""Task 4.2 helper: list the distinct refusal texts (numbers and ids masked) on the stored held-out T4 episodes of the
four lines, boards 0108 0051 0031 0024 0044 0018, seeds 0-2, so the category map is written from the full set."""
import collections, glob, json, re, sys
B = "0108 0051 0031 0024 0044 0018".split()
D = {"fcr1g17": "seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl",
     "base27b": "meas_27b/runs/episodes_T4/base_qwen38/T4_board_%s__s%d.jsonl",
     "cs4": "rev1229/cs4_sft/episodes_T4/cs4_qwen35_9b_ft1/T4_board_%s__s%d.jsonl",
     "teacher": "rev1229/teacher_dsv41f/T4_board_%s_*__s%d.jsonl"}


def reasons(o):
    s = str(o.get("reason"))
    m = re.search(r"resulting design: refused \((.*)\)$", s)
    if m:
        return [m.group(1)]
    p = [x for x in re.split(r"; \[\d+\] ", s) if "applicable" not in x and not x.startswith("bundle refused")]
    return p or [s]


mask = lambda p: re.sub(r"\b[A-Z]+\d+\b", "X", re.sub(r"-?\d+(\.\d+)?", "#", p))[:160]
if __name__ == "__main__":
    C, K = collections.Counter(), collections.Counter()
    for ln, pat in D.items():
        for b in B:
            for s in range(3):
                fs = glob.glob(pat % (b, s))
                if len(fs) != 1:
                    print("FILES", ln, b, s, fs); continue
                for l in open(fs[0]):
                    r = json.loads(l)
                    if r.get("type") != "decision":
                        continue
                    o = r["outcome"]; K[(ln, o["kind"])] += 1
                    if o["kind"] == "refused":
                        for p in reasons(o):
                            C[mask(p)] += 1
    print(sorted(K.items()))
    for k, v in C.most_common():
        print(v, k)
