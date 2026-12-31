import numpy as np,json,subprocess
from scipy.signal import lfilter,butter,sosfilt,fftconvolve
from tl import *
R=44100;N=int(DUR*R);rg=np.random.default_rng(5)
raw=np.frombuffer(subprocess.run('ffmpeg -v error -i vo.mp3 -ac 1 -ar 44100 -f f32le -'.split(),capture_output=True).stdout,'f4').copy()
vo=np.zeros(N)
for b in range(NB):
    a,e=int(cuts[b]*R),int(min(cuts[b+1]*R,len(raw)));x=raw[a:e].copy();f=300;x[:f]*=np.linspace(0,1,f);x[-f:]*=np.linspace(1,0,f)
    o=a+int(off[b]*R);vo[o:o+len(x)]+=x
flt=lambda x,f,t:sosfilt(butter(2,f,t,fs=R,output='sos'),x,axis=0)
vo=flt(vo,75,'high')
mus=np.zeros((N,2));fx=np.zeros((N,2))
def put(B,x,t,g=1,p=0):
    i=int(t*R)
    if i<0 or i>=N:return
    x=x[:N-i];B[i:i+len(x),0]+=x*g*np.sqrt((1-p)/2);B[i:i+len(x),1]+=x*g*np.sqrt((1+p)/2)
mt=lambda m:440*2**((m-69)/12)
from functools import lru_cache
@lru_cache(None)
def krar(m,d=2.2):
    P=R/mt(m);k=int(P);n=int(d*R);x=np.zeros(n);x[:k]=rg.uniform(-1,1,k);x[:k]=np.convolve(x[:k],[.3,.4,.3],'same')
    a=np.zeros(k+2);a[0]=1;fr=P-k;a[k]=-.996*(1-fr*.5-.0);a[k+1]=-.996*(fr*.5);y=lfilter([1],a,x);y*=np.exp(-np.arange(n)/R*1.3);return y/np.abs(y).max()
def drum(f0,f1,d,noise=.2):
    n=int(d*R);t=np.arange(n)/R;f=f1+(f0-f1)*np.exp(-t*28);y=np.sin(2*np.pi*np.cumsum(f)/R)*np.exp(-t*(4.2/d))
    return np.tanh(1.6*(y+noise*flt(rg.normal(0,1,n),1800,'low')*np.exp(-t*60)))
KB=drum(150,62,.75,.5);KH=drum(330,190,.22,.9);CL=flt(rg.normal(0,1,5000),1500,'high')*np.exp(-np.arange(5000)/700)
def pad(ms,d,cut=900,att=1.2):
    n=int(d*R);t=np.arange(n)/R;y=np.zeros((n,2))
    for m in ms:
        for c in(0,1):
            for dt in(-.09,.02,.08):
                ph=(mt(m+dt*(1 if c else -1))*t+rg.random())%1;y[:,c]+=2*ph-1
    y=flt(y,cut,'low');e=np.minimum(1,t/att)*np.minimum(1,(d-t)/1.2);return y*e[:,None]/(len(ms)*3)
def addpad(ms,a,b,g,cut=900,att=1.2):
    y=pad(ms,b-a+1,cut,att);i=int(max(a,0)*R);y=y[:N-i];mus[i:i+len(y)]+=y*g
def flute(m,d):
    n=int(d*R);t=np.arange(n)/R;v=1+.006*np.sin(2*np.pi*5.2*t)*np.minimum(1,t/.4);ph=2*np.pi*np.cumsum(mt(m)*v)/R
    e=np.minimum(1,t/.09)*np.minimum(1,(d-t)/.18);y=np.sin(ph)+.28*np.sin(2*ph)+.1*np.sin(3*ph);nz=flt(rg.normal(0,1,n),2500,'high')*.05
    return (y*(1+.12*np.sin(2*np.pi*5.2*t))+nz)*e
s=[bs(b) for b in range(1,14)]+[DUR]
MIN=[50,51+1,55-0,57,60];TZm=[50,52,53,57,58];TZ=[50,52,54,57,59]   # D tizita minor / major
BT=.6
def arp(a,b,sc,pat,g,step=BT/2,oc=0):
    t=a;i=0
    while t<b-.1:
        q=pat[i%len(pat)]
        if q is not None:
            m=sc[q%5]+12*(q//5)+oc;put(mus,krar(m),t+rg.uniform(0,.008),g*(1 if i%4==0 else .7),.35*np.sin(i*1.7))
        t+=step;i+=1
def mel(a,notes,sc,g):
    t=a
    for q,d in notes:
        if q is not None:put(mus,flute(sc[q%5]+12*(q//5)+12,d*BT*1.05),t,g,-.15)
        t+=d*BT
def beat(a,b,g,pat='B..hB.h.'):
    t=a;i=0
    while t<b-.05:
        c=pat[i%8]
        if c=='B':put(mus,KB,t,g)
        if c=='h':put(mus,KH,t,g*.5,.3)
        t+=BT/2;i+=1
P1=[0,None,3,4,5,None,4,3,0,None,2,3,4,3,2,None];P2=[0,3,5,4,3,5,7,5,0,2,4,5,4,2,3,None]
# sections
addpad([38,50,57],0,s[1],.5);arp(.2,s[1],TZm,P1,.30);mel(1.5,[(7,2),(8,1),(7,1),(5,3),(None,1),(5,1),(7,1),(5,1),(3,3)],TZm,.055)
addpad([38,50,53],s[1],s[3],.42);arp(s[1],s[3],TZm,P1,.26)
addpad([46,53,58],at(3,'ጣሊያንኛው'),s[3],.35,700)
hits=[]
for q in(0,.6,.9,1.2,1.8,2.4,2.7,3.0,3.6,3.9,4.2):
    if s[3]+.1+q<s[4]:put(mus,KB,s[3]+.1+q,.75);hits.append(s[3]+.1+q)
addpad([38,45,50],s[3],s[5],.5,1100);arp(s[4],s[5],TZm,P2,.36,BT/2);beat(s[4],s[5],.62);arp(s[3],s[4],TZm,P2,.26)
addpad([38,50,57],s[5],s[6],.36);arp(s[5],s[6],TZm,P1,.28);beat(s[5],s[6],.28,'B...h...')
addpad([36,43,48-1+0],s[6],s[8],.48,420,2);
t=s[6]
while t<s[8]-.3:put(mus,KB,t,.34);put(mus,KB,t+.24,.22);t+=1.2
addpad([62,63],s[7],s[8],.10,1600,2.5)
addpad([38,45,50,57],s[8],s[9],.62,1500,.15);beat(s[8],s[9],.95,'B.hBB.hh');arp(s[8],s[9],TZm,P2,.42,BT/2,12);mel(s[8]+.6,[(5,1),(7,1),(8,2),(7,1),(5,1),(4,1),(5,3)],TZm,.07)
addpad([38,50,54,57],s[9],s[10],.42,800);arp(s[9],s[10],TZ,P1,.28);mel(s[9]+.6,[(5,2),(4,1),(3,3),(None,1),(3,1),(4,1),(5,3)],TZ,.05)
addpad([35,50,54],s[10],s[11],.42,700);arp(s[10],s[11],TZ,P1,.22);beat(s[10],s[11],.22,'B.......')
addpad([38,50,54,57,62],s[11],DUR-.2,.6,1300,.6);arp(s[11],DUR-1.6,TZ,P2,.36);v=at(12,'አድዋ');beat(s[11],v,.45);beat(v,s[12],.85,'B.hBB.hh');beat(s[12],DUR-1.7,.4)
mel(v,[(7,1),(8,1),(9,1),(10,3),(9,1),(8,1),(7,3)],TZ,.07)
put(mus,KB,DUR-1.6,.8)
for q in(0,3,5,7):put(mus,krar(TZ[q%5]+12*(q//5)),DUR-1.6+q*.02,.4)
# effects
def noise(d,lo,hi,seed=0):
    return flt(flt(np.random.default_rng(seed).normal(0,1,int(d*R)),lo,'high'),hi,'low')
def bed(a,b,lo,hi,g,sp=.6,seed=1):
    d=b-a+.8;x=noise(d,lo,hi,seed);t=np.arange(len(x))/R;x/=x.std();put(fx,x*np.minimum(1,t/.5)*np.minimum(1,(d-t)/.5)*(1+.45*np.sin(t*sp*2*np.pi)),a-.3,g)
bed(.3,s[1],150,600,.020,.13);bed(at(6,'የጣሊያኖችን'),at(6,'ምሽጉም'),900,5200,.022,.9,4)
bed(s[7],s[8],120,520,.030,.2,6);bed(s[8],s[9],40,170,.10,3.1,7);bed(s[8],s[9],400,1800,.018,2.3,8);bed(s[4],s[5],60,260,.045,3.3,9);bed(s[10],s[11],70,300,.035,1.7,10);bed(v-.3,s[12],500,2300,.020,.7,12)
r=np.random.default_rng(9)
for a,b,g in((s[6],s[7],.05),(s[7],s[8],.02)):
    for _ in range(int((b-a)*9)):
        x=CL[:int(r.integers(150,900))]*r.random()**2;put(fx,x,r.uniform(a,b),g*2,r.uniform(-.5,.5))
def whoosh(t,g,d=.6):
    n=int(d*R);x=noise(d,300,3800,int(t*10));x/=x.std();u=np.arange(n)/n;put(fx,x*np.sin(np.pi*u)**2.5,t-d*.55,g)
prev='01'
for q in SH[1:]:
    whoosh(q[0]+.2,.055 if q[1]!=prev else .028);prev=q[1]
whoosh(s[8]+.15,.17,1.0);put(fx,drum(95,34,1.9,.4),s[8]+.12,.75);put(fx,drum(95,34,1.9,.4),v,.6);put(fx,drum(95,36,1.6,.3),.35,.5)
for q in('ትችላለች','ግዴታዋ'):put(fx,krar(74 if q[0]=='ት' else 50),at(3,q),.35)
# reverb
t=np.arange(int(1.7*R))/R;ir=np.stack([np.random.default_rng(k).normal(0,1,len(t)) for k in(1,2)],1)*np.exp(-t*3.6)[:,None];ir=flt(flt(ir,250,'high'),5000,'low');ir/=np.sqrt((ir**2).sum(0))
wet=lambda x:np.stack([fftconvolve(x[:,c],ir[:,c])[:N] for c in(0,1)],1)
mus=mus+.28*wet(mus);fx=fx+.22*wet(fx)
rms=lambda x:np.sqrt((x**2).mean())
act=np.abs(vo)>.01;vo/=np.sqrt((vo[act]**2).mean());mus/=rms(mus)
env=np.sqrt(lfilter([1/(.18*R)],[1,-(1-1/(.18*R))],vo**2));env=np.clip(env/.6,0,1);env=np.maximum(env,np.r_[env[int(.12*R):],np.zeros(int(.12*R))])
duck=10**(-(8*env)/20)
sec=np.interp(np.arange(N)/R,[0,s[8]-.1,s[8]+.1,s[9],s[9]+.6,v-.1,v+.2,s[12],s[12]+.5,DUR],[1,1,1.05,1.05,.95,1,1.1,1.1,1,1])
mix=vo[:,None]*.16+mus*(.050*duck*sec)[:,None]+fx*.30*(.55+.45*(duck[:,None]))
mix=np.tanh(mix*1.6)/1.6
fo=np.ones(N);k=int(.6*R);fo[-k:]=np.linspace(1,0,k);mix*=fo[:,None]
v1=vo*.16;m1=(mus*(.050*duck*sec)[:,None]).mean(1)+(fx*.3).mean(1)
print('voice/bed dB while speaking: %.1f'%(20*np.log10(rms(v1[act])/rms(m1[act]))),'per block',[round(20*np.log10(rms(v1[int(s[b]*R):int(s[b+1]*R)])/rms(m1[int(s[b]*R):int(s[b+1]*R)])),1) for b in range(13)])
json.dump(hits,open('hits.json','w'))
import wave
w=wave.open('mix.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(R);w.writeframes((np.clip(mix,-1,1)*32767).astype('<i2').tobytes());w.close()
