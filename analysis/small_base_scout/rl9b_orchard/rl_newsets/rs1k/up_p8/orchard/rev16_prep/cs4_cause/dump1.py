import json,sys
recs=[json.loads(l) for l in open(sys.argv[1])]
H=recs[0]; P=H['problem']
print(json.dumps(P['constraints']))
print(json.dumps(P['reading0'])[:3500])
print(P['brief_text'][:3500])
D=[r for r in recs if r['type']!='header']
print([r['type'] for r in D][:6], D[0].keys())
print(json.dumps({k:v for k,v in D[0].items() if k not in('context','actor')})[:3000])
r=[x for x in D if x['type']=='decision'][0]
print(json.dumps(r['node'])[:6000])
for m in r['context']['messages']: print('=====',m['role']); print(m['content'][:6000])
print('=====REASON'); print((r['reply'].get('reasoning') or '')[:3000]); print('=====ANS'); print(r['shown'])
