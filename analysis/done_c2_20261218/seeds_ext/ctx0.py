"""First-prompt equality: md5 of the first decision's context (third record) for every episode in the given line dirs;
per problem the set of md5 over all lines and seeds must have one element. Prints counts; exit 1 on any difference."""
import glob, hashlib, json, os, sys, collections
S = collections.defaultdict(set); N = collections.Counter(); seeds = collections.defaultdict(set)
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, "*__s*.jsonl")):
        with open(f) as fh:
            h = json.loads(fh.readline()); fh.readline(); dec = json.loads(fh.readline())
        S[h["problem_id"]].add(hashlib.md5(json.dumps(dec.get("context"), sort_keys=True).encode()).hexdigest()[:10])
        N[h["problem_id"]] += 1; seeds[h["problem_id"]].add(h["seed"])
bad = [p for p in S if len(S[p]) != 1]
print("first prompts: %d problems, %d episodes, seeds %s; problems with >1 first prompt: %s"
      % (len(S), sum(N.values()), sorted(set().union(*seeds.values())), bad or "none"))
sys.exit(1 if bad else 0)
