import json,sys
def show(o,ind=0,k=''):
    p='  '*ind
    if isinstance(o,dict):
        print(p+k+' {%d}'%len(o))
        if ind<4:
            for a,b in list(o.items())[:45]: show(b,ind+1,str(a))
    elif isinstance(o,list):
        print(p+k+' [%d]'%len(o))
        if o and ind<4: show(o[0],ind+1,'0')
    else:
        print(p+k+' = '+repr(o)[:int(sys.argv[3]) if len(sys.argv)>3 else 160])
n=int(sys.argv[2])
for i,l in enumerate(open(sys.argv[1])):
    if i==0 or i==n: show(json.loads(l))
    if i>=n: break
