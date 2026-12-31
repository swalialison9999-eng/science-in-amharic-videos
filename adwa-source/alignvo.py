import numpy as np,onnxruntime as ort,json,unicodedata,subprocess,re
V=json.load(open('dl/vocab.json')) if __import__('os').path.exists('dl/vocab.json') else None
raw=subprocess.run('ffmpeg -v error -i vo.mp3 -ac 1 -ar 16000 -f f32le -'.split(),capture_output=True).stdout
a=np.frombuffer(raw,'f4');dur=len(a)/16000
a=(a-a.mean())/(a.std()+1e-7)
s=ort.InferenceSession('dl/al.onnx');print([i.name for i in s.get_inputs()])
# 20s windows, 2s overlap context
L=[];step=320;W=20*16000;C=2*16000
for st in range(0,len(a),W):
    b=max(0,st-C);e=min(len(a),st+W+C)
    x=a[b:e][None]
    f={s.get_inputs()[0].name:x}
    if len(s.get_inputs())>1:f[s.get_inputs()[1].name]=np.ones(x.shape,'i8')
    o=s.run(None,f)[0][0]
    k0=(st-b)//step;n=min(W,len(a)-st)//step
    L.append(o[k0:k0+n])
L=np.concatenate(L);L=L-np.log(np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True))-L.max(1,keepdims=True)
C={'HH':'h','SH':'sh','SZ':'s','CH':'ch','NY':'ny','GLOTTAL':'','PHARYNGEAL':'','KX':'h','ZH':'zh','TH':'t','CHH':'ch','PH':'p','TS':'ts','TZ':'ts','X':'h','Q':'q','J':'j'}
def rom(w):
    r=''
    for c in w:
        n=unicodedata.name(c,'')
        m=re.match(r'ETHIOPIC SYLLABLE (?:(GLOTTAL|PHARYNGEAL) )?([A-Z]+)$',n)
        if not m:continue
        if m[1]:cons='';vow=m[2]
        else:
            cc=re.match(r'([^AEIOU]+)(.*)',m[2]);cons,vow=cc[1],cc[2]
        lab=''
        if cons.endswith('W') and len(cons)>1:cons=cons[:-1];lab='w'
        cons=C.get(cons,cons.lower())
        vow={'A':'a' if m[1] or cons=='h' else 'e','U':'u','I':'i','AA':'a','EE':'e','E':'' if not m[1] else 'i','O':'o','WA':'wa'}.get(vow,'a')
        r+=cons+lab+vow
    return r
blocks=[b.split() for b in open('script.txt').read().strip().split('\n\n')]
words=[(i,w,rom(w)) for i,b in enumerate(blocks) for w in b]
tok=[];own=[]
for k,(i,w,r) in enumerate(words):
    for c in r: tok.append(V[c]);own.append(k)
# viterbi CTC
S=[0]
for t in tok:S+=[t,0]
S=np.array(S);N=len(S);T=len(L);D=np.full(N,-1e9);D[0]=L[0,0];D[1]=L[0,S[1]];B=np.zeros((T,N),'i1')
skip=np.zeros(N,bool)
for j in range(2,N):skip[j]=S[j]!=0 and S[j]!=S[j-2]
for t in range(1,T):
    c0=D;c1=np.r_[-1e9,D[:-1]];c2=np.where(skip,np.r_[-1e9,-1e9,D[:-2]],-1e9)
    m=np.stack([c0,c1,c2]);B[t]=m.argmax(0);D=m.max(0)+L[t,S]
j=N-1 if D[N-1]>D[N-2] else N-2;P=[0]*T
for t in range(T-1,-1,-1):P[t]=j;j-=int(B[t,j])
fr=T/dur;out=[]
for k,(i,w,r) in enumerate(words):
    ts=[t for t in range(T) if P[t]%2 and own[P[t]//2]==k]
    sc=np.exp(np.mean([L[t,S[P[t]]] for t in ts]))
    out.append(dict(b=i,w=w,r=r,s=round(ts[0]/fr,3),e=round((ts[-1]+1)/fr,3),p=round(float(sc),2)))
json.dump(dict(dur=dur,words=out),open('words.json','w'),ensure_ascii=False)
print('dur',dur)
for i in range(len(blocks)):print(i+1,' '.join(f"{o['w']}[{o['s']:.1f}|{o['p']}]" for o in out if o['b']==i))
