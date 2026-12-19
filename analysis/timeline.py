import re,sys,os,glob,json
R=sys.argv[1]
def t2s(t):
    h,m,s=map(int,t.strip().split(':')); return h*3600+m*60+s
res={}
for d in sorted(glob.glob(R+'/chb*/')):
    p=os.path.basename(d.rstrip('/'))
    txt=open(glob.glob(d+'*-summary.txt')[0]).read()
    files=[];cur=None;off=0;prev_end=None
    for line in txt.splitlines():
        line=line.strip()
        if line.startswith('File Name:'):
            cur={'name':line.split(':',1)[1].strip(),'sz':[]};files.append(cur)
        elif line.startswith('File Start Time:') and cur is not None:
            cur['st']=line.split(':',1)[1]
        elif line.startswith('File End Time:') and cur is not None:
            cur['et']=line.split(':',1)[1]
        elif re.match(r'Seizure( \d+)? Start Time',line):
            cur['sz'].append([int(re.findall(r'(\d+) seconds',line)[0]),None])
        elif re.match(r'Seizure( \d+)? End Time',line):
            cur['sz'][-1][1]=int(re.findall(r'(\d+) seconds',line)[0])
    # absolute timeline
    have_t=all('st' in f for f in files)
    segs=[];szs=[]
    if have_t:
        day=0;last=-1
        for f in files:
            s=t2s(f['st'])%86400 if t2s(f['st'])>=0 else 0
            # handle hours like 24:xx
            raw=t2s(f['st']); 
            a=raw+day*86400
            if a<last: day+=1; a+=86400
            e=t2s(f['et'])+day*86400
            if e<a: e+=86400
            # if 'et' hour >=24 format
            segs.append((a,e,f['name'])); last=a
            for st,en in f['sz']: szs.append((a+st,a+en))
    nsz=sum(len(f['sz']) for f in files)
    out={'files':len(files),'seizures':nsz,'timed':have_t}
    if have_t:
        szs.sort()
        rec=sum(e-a for a,e,_ in segs)/3600
        out['rec_h']=round(rec,1)
        for gap in (30*60,):
            lead=[s for i,s in enumerate(szs) if i==0 or s[0]-szs[i-1][1]>=gap]
        out['lead_30min']=len(lead)
        # preictal coverage: 30 min before onset (SPH 5 min -> [onset-35,onset-5]) recorded fraction>=50%
        def covered(a,b):
            return sum(max(0,min(b,e)-max(a,s)) for s,e,_ in segs)
        for name,(pre,sph) in {'pre30_sph0':(1800,0),'pre30_sph5':(1800,300)}.items():
            ok=[s for s in lead if covered(s[0]-pre-sph,s[0]-sph)>=0.5*pre]
            out[name]=len(ok)
        for hrs in (4,1):
            buf=hrs*3600; tot=0
            for a,e,_ in segs:
                # subtract buffered seizure zones
                pts=[(max(a,s0-buf),min(e,s1+buf)) for s0,s1 in szs if s1+buf>a and s0-buf<e]
                pts.sort(); cov=0;cs=None;ce=None
                for x,y in pts:
                    if cs is None: cs,ce=x,y
                    elif x<=ce: ce=max(ce,y)
                    else: cov+=ce-cs; cs,ce=x,y
                if cs is not None: cov+=ce-cs
                tot+=(e-a)-cov
            out[f'inter_{hrs}h_h']=round(tot/3600,1)
    res[p]=out
for p,o in res.items(): print(p,o)
print('total seizures',sum(o['seizures'] for o in res.values()))
