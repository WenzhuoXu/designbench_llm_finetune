import json, os, sys, glob
# For each open (.partial) episode: decisions so far, last decision's prompt_len / think / answer / latency.
d = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(d, '*.partial'))):
    last, n = None, 0
    with open(p, errors='replace') as f:
        for l in f:
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get('type') == 'decision':
                n += 1; last = r
    if last is None:
        rows.append((0, 0, 0, 0, 0)); continue
    c = last.get('context') or {}; rp = last.get('reply') or {}
    rows.append((n, c.get('prompt_len') or 0, rp.get('think_tokens') or 0, rp.get('answer_tokens') or 0, int(rp.get('latency_s') or 0)))
rows.sort()
pl = [r[1] for r in rows if r[0]]
lat = [r[4] for r in rows if r[0]]
print('open', len(rows), 'prompt_len mean', sum(pl) // max(1, len(pl)), 'max', max(pl or [0]), 'latency mean', sum(lat) // max(1, len(lat)))
print(' '.join('%d:%d/%d/%d' % (r[0], r[1], r[2], r[4]) for r in rows))
