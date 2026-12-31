import puppet as PP
import act4
import sys,cv2,numpy as np,subprocess,math,functools
from PIL import Image,ImageDraw,ImageFont
from tl import *
_j=[j for j,s in enumerate(SH) if s[1]=='04'][0]
SH[_j:_j+1]=[(SH[_j][0],'04',(415,425,2.25),(425,415,2.55)),(31.74,'04',(690,225,2.2),(690,222,2.4)),(act4.TC-.05,'04',(655,250,1.62),(650,255,1.75)),(33.42,'04',(672,378,1.06),(672,306,1.25)),(34.52,'04',(1085,440,2.1),(1055,435,1.8))]
END=[s[0] for s in SH[1:]]+[DUR]
cv2.setNumThreads(1);W_,H_=1920,1080;hw,hh=960,540;SS=2
tile={'02':[(425,225,100,50,[(130,116,43,30),(266,115,33,30)])],
'03':[(460,195,110,55,[(122,110,57,39),(295,118,48,37)]),(740,150,110,55,[(110,110,55,38),(287,110,48,37)])],
'04':[(640,140,80,40,[(115,61,33,24),(243,65,38,24)])],
'06':[(505,120,90,45,[(120,115,56,37),(283,114,45,34)]),(230,245,70,35,[(168,41,34,23),(276,41,30,23)])],
'07':[(480,245,90,45,[(113,111,45,32),(261,121,35,29)]),(660,250,110,55,[(87,94,33,26),(228,84,42,32)])],
'08':[(490,290,90,45,[(172,98,28,26),(282,94,24,26)])],
'10':[(655,185,90,45,[(126,106,53,36),(291,109,44,33)])],
'12':[(515,145,90,45,[(131,107,47,33),(276,101,40,31)]),(755,188,90,45,[(114,100,50,37),(268,99,45,36)])]}
rng=np.random.default_rng(3)
def fbm(n,seed):
    r=np.random.default_rng(seed);o=np.zeros((n,n),'f4');a=1
    for k in(4,8,16,32,64):
        g=r.random((k,k)).astype('f4');g=np.pad(g,2,'wrap');s=n//k
        g=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)[2*s:2*s+n,2*s:2*s+n];o+=a*g;a*=.5
    return (o-o.min())/(o.max()-o.min())
N1,N2=fbm(1024,1),fbm(1024,2)
@functools.lru_cache(10)
def load(k,src=None):
    im=cv2.imread(src or f'img/{k}.jpg');im=cv2.bilateralFilter(im,5,12,3)
    im=cv2.resize(im,None,fx=SS,fy=SS,interpolation=cv2.INTER_LANCZOS4)
    im=cv2.addWeighted(im,1.45,cv2.GaussianBlur(im,(0,0),1.6),-.45,0)
    d=cv2.imread(f'img/{k}_d.png',-1).astype('f4')/65535
    d=cv2.GaussianBlur(cv2.dilate(d,np.ones((5,5))),(0,0),1.2)
    lids=[]
    for fi,(x,y,w,h,es) in enumerate(tile.get(k,[])):
        a=[]
        for cx,cy,rx,ry in es:
            X,Y=(x+cx*w/400)*SS,(y+cy*h/200)*SS;RX,RY=rx*w/400*SS+1.5,ry*h/200*SS+1.5
            p=im[int(Y+RY+2):int(Y+RY+7),int(X-RX*.4):int(X+RX*.4)].reshape(-1,3)
            p=p[np.argsort(p.sum(1))][len(p)//2:];a.append((X,Y,RX,RY,np.median(p,0)))
        lids.append(a)
    wat=None
    if k=='06':
        hsv=cv2.cvtColor(cv2.imread('img/06.jpg'),cv2.COLOR_BGR2HSV);m=((hsv[...,0]>75)&(hsv[...,0]<115)&(hsv[...,1]>45)).astype('f4');m[:395]=0;m[:,:975]=0
        wat=cv2.GaussianBlur(cv2.erode(m,np.ones((3,3))),(0,0),2)
    return im,d,lids,wat
def lid(im,e,c):
    X,Y,RX,RY,col=e;x0,x1,y0,y1=int(X-RX-4),int(X+RX+5),int(Y-RY-4),int(Y+RY+6)
    q=4;r=im[y0:y1,x0:x1];big=cv2.resize(r,None,fx=q,fy=q,interpolation=cv2.INTER_CUBIC);h,w=big.shape[:2]
    yy,xx=np.mgrid[0:h,0:w];u=(xx/q+x0-X)/RX;v=(yy/q+y0-Y)/RY
    curve=-1+c*1.55+.35*(1-u*u)*c
    inn=(u*u+v*v<1.0)&(v<curve);big[inn]=col*.93
    ln=(np.abs(v-curve)<1.6/RY)&(u*u+v*v<1.0);big[ln]=(18,20,28)
    im[y0:y1,x0:x1]=cv2.resize(big,(r.shape[1],r.shape[0]),interpolation=cv2.INTER_AREA)
def blink(k,f,t):  # closure 0..1
    P=3.1+.7*((f*37+int(k)*13)%5)/5;x=(t+1.3*f+int(k)*.77)%P
    return max(0,1-abs(x-.12)/.12) if x<.24 else 0
LIGHT={'07':[(67,235,120,.30),(975,570,230,.45)],'08':[(652,350,260,.6)]}
SUN={'01':(337,185),'09':(640,175),'12':(1033,245)}
FLAG={'12':[(58,425,120,100),(246,400,78,75),(1186,388,106,90),(1074,418,76,55),(978,422,54,46),(350,385,40,34)],'05':[(410,335,44,62),(530,330,55,42)],'10':[(955,300,40,30)]}
MIST={'01':.5,'05':.32,'08':.5,'09':.3}
DUST={'09':.55,'11':.42,'05':.22}
MOTE={'02':(120,.55),'03':(110,.5),'07':(50,.35),'09':(170,.5),'11':(120,.4),'01':(60,.35),'12':(140,.6),'10':(70,.35),'04':(90,.4),'06':(60,.35),'05':(90,.35),'08':(50,.3)}
px,py=np.meshgrid((np.arange(hw)+.5)*2,(np.arange(hh)+.5)*2);px=px.astype('f4')-W_/2;py=py.astype('f4')-H_/2
vig=(1-.30*np.clip(((px/W_*2)**2+(py/H_*2)**2)/2,0,1)**1.5).astype('f4')
pr=rng.random((200,6)).astype('f4')
dot=np.exp(-((np.mgrid[-12:13,-12:13]**2).sum(0))/28.).astype('f4')
def ease(x):return x*x*(3-2*x)*.55+x*.45
def shot(i,t):
    t0,k,c0,c1=SH[i];d=END[i]-t0;x=min(1.15,max(-.1,(t-t0)/d));e=ease(min(max(x,0),1))+(min(x,0)+max(x-1,0))*.45
    cx,cy,z=(c0[j]+(c1[j]-c0[j])*e for j in range(3));z=max(z,1.05)
    im,D,lids,wat=load(k)
    act=[(fc,blink(k,f,t)) for f,fc in enumerate(lids)]
    if k=='04':im,D=act4.pose(t,load)
    elif k in PP.PR:
        pd=cv2.imread(f'pup/{k}_pd.png',-1).astype('f4')/65535
        g=[s for s in range(len(SH)) if SH[s][1]==k]
        im,D,POSE[i]=PP.pose(k,im,D,load(k,f'pup/{k}_p.png')[0],pd,lids,t,SH[g[0]][0],END[g[-1]],[(lid,q,b) for fc,b in act if b>.05 for q in fc])
    elif any(b>.05 for _,b in act):
        im=im.copy()
        for fc,b in act:
            if b>.05:
                for q in fc:lid(im,q,b)
    # amplitude
    sx=sy=0
    if k=='09':sx=2.2*math.sin(t*23)+1.4*math.sin(t*37);sy=2.6*math.sin(t*29)
    if k=='04':
        for h in HIT:
            if 0<=t-h<.35:z*=1+.02*math.exp(-(t-h)*14)
    if k=='04' and 0<=t-act4.TC<.6:
        q=math.exp(-(t-act4.TC)*7);z*=1+.10*q;sx+=6*q*math.sin(t*61);sy+=7*q*math.sin(t*53)
    s=1344/W_/z;CAM[i]=None
    hwv,hhv=672/z,378/z;m=8
    cx=min(max(cx,hwv+m),1344-hwv-m);cy=min(max(cy,hhv+m),756-hhv-m)
    par=20*(x-.5)*(1 if (i%2==0) else -1)+3*math.sin(t*.9);pary=5*math.sin(t*.7+1)
    dol=.10*(e-.5)*(1 if c1[2]>=c0[2] else -1)
    if k in PP.PR:par*=.45;pary*=.6;dol*=.5
    CAM[i]=(cx+sx,cy+sy,s,dol,par,pary);bx=cx+sx+px*s;by=cy+sy+py*s;qx,qy=bx,by
    for _ in range(3):
        d=cv2.remap(D,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)-.4
        g=1-dol*d;qx=cx+sx+px*s*g-d*par;qy=cy+sy+py*s*g-d*pary
    d=d+.4
    if wat is not None:
        w=cv2.remap(wat,qx,qy,1);qx=qx+w*2.2*np.sin(qy*.35-t*7);qy=qy+w*1.8*np.sin(qx*.22+qy*.12-t*6)
    for fx,fy,fw,fh in FLAG.get(k,[]):
        u=(qx-fx)/fw;v=(qy-fy)/fh;mk=np.clip(np.minimum(np.minimum(u,1-u),np.minimum(v,1-v))*5,0,1)
        if mk.max()>0:qy=qy+mk*fh*.055*np.sin(u*7-t*7+fx)
    for fx,fy,fw,fh,am in CAPE.get(k,[]):
        u=(qx-fx)/fw;v=(qy-fy)/fh;mk=np.clip(np.minimum(np.minimum(u,1-u)*3,np.minimum(v*1.2,(1-v)*5)),0,1)
        if mk.max()>0:qx=qx+mk*am*np.sin(v*5-t*3.1+fx)
    if k in('05','11'):
        mk=np.clip((d-.12)*6,0,1)*np.clip((.75-d)*5,0,1);qy=qy+mk*1.1*np.sin(qx*.075+t*9)
    if k=='12':
        mk=np.clip((qy-(470 if k=='12' else 380))/60,0,1)*np.clip((.45-d)*8,0,1);qy=qy+mk*1.5*np.sin(qx*.11+t*8)
    MX=cv2.resize(qx,(W_,H_),interpolation=1)*SS;MY=cv2.resize(qy,(W_,H_),interpolation=1)*SS
    fr=cv2.remap(im,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype('f4')
    gain=vig.copy();add=np.zeros((hh,hw,3),'f4')
    for j,(lx,ly,r,a) in enumerate(LIGHT.get(k,[])):
        fl=.55*math.sin(t*11+j)+.3*math.sin(t*17.3+2*j)+.25*math.sin(t*5.1)
        q=np.exp(-((qx-lx)**2+(qy-ly)**2)/r**2);gain*=1+a*q*(.35+.38*fl);add+=q[...,None]*np.array([6,22,38])*(1+.5*fl)
    if k in SUN:
        lx,ly=SUN[k];dx,dy=qx-lx,qy-ly;r2=dx*dx+dy*dy;p=1+.12*math.sin(t*1.7)
        an=np.arctan2(dy,dx);ray=.5+.5*np.sin(an*9+t*.35)*np.sin(an*5-t*.22)
        q=(np.exp(-r2/150**2)*.5+np.exp(-r2/420**2)*(.12+.28*ray))*p*np.clip(1.15-d*1.6,.1,1);add+=q[...,None]*np.array([42,90,128])
    def nz(N,sc,vx,vy):
        return cv2.remap(N,((qx*sc+t*vx)%1023).astype('f4'),((qy*sc+t*vy)%1023).astype('f4'),1)
    if k in MIST:
        n=nz(N1,1.1,26,3)*nz(N2,.7,-14,5);y=np.exp(-((qy-(430 if k!='08' else 600))/(130 if k!='08' else 170))**2)
        a=np.clip(n*3-.45,0,1)*y*np.clip(1-d*(2.2 if k!='08' else 1.1),0,1)*MIST[k]
        col=np.array([190,215,240],'f4') if k!='08' else np.array([120,95,80],'f4');add+=a[...,None]*col*.55;gain*=1-.45*a
    if k in DUST:
        n=nz(N2,.9,-70,-12)*nz(N1,.6,-40,-8);y=np.clip((qy-(400 if k!='11' else 440))/200,0,1)
        a=np.clip(n*3.2-.5,0,1)*y*DUST[k];add+=a[...,None]*np.array([115,160,200])*.7;gain*=1-.6*a
    if k in MOTE:
        n,a=MOTE[k];lay=np.zeros((hh+60,hw+60),'f4');sp=5 if k in('09','11') else 1
        for q in pr[:n]:
            z0=.4+q[2];X=((q[0]*1100+t*(8+22*q[3])*sp*z0-(cx-672)*z0*.5)%1000);Y=((q[1]*620-t*(5+9*q[4])+8*math.sin(t+q[5]*9))%580)
            X,Y=int(X),int(Y);b=a*(.45+.55*math.sin(t*1.6+q[5]*30))
            if b>0:
                sz=max(5,int(4+z0*9))|1;kd=cv2.resize(dot,(sz,sz));P=lay[Y:Y+sz,X:X+sz];P+=(b*kd)[:P.shape[0],:P.shape[1]]
        add+=lay[30:30+hh,30:30+hw,None]*np.array([130,190,225] if k not in('08',) else [150,130,110])*.8
    fr=fr*cv2.resize(gain,(W_,H_))[...,None]+cv2.resize(add,(W_,H_))
    if i==len(SH)-1:
        q=1;fr=fr*(1-q)+cv2.GaussianBlur(cv2.resize(fr,(480,270),interpolation=3),(0,0),5).repeat(4,0).repeat(4,1)*.42*q if q<1 else cv2.resize(cv2.GaussianBlur(cv2.resize(fr,(480,270),interpolation=3),(0,0),5),(W_,H_))*.42
    return fr
HIT=[];CAM={};POSE={}
CAPE={'12':[(630,300,60,250,2.2),(880,330,60,200,2.2),(395,330,70,210,2.0)],'03':[(560,470,60,200,1.2)]}
def font(w,s):return ImageFont.truetype(f'dl/f{w}.ttf',s)
def trim(I):
    b=I.getbbox();return np.asarray(I.crop(b)).astype('f4')
def shadow(I,r=9,o=1.0):
    a=np.asarray(I)[...,3];s=cv2.GaussianBlur(a,(0,0),r).astype('f4')*1.5*o;S=np.zeros(np.asarray(I).shape,'u1');S[...,3]=np.clip(s,0,215)
    return Image.alpha_composite(Image.fromarray(S),I)
GOLD=(255,205,84,255);WH=(255,255,255,255)
def text(lines,anchor='mm'):
    I=Image.new('RGBA',(1920,420));D=ImageDraw.Draw(I);y=130
    for s,w,sz,c in lines:
        D.text((960,y),s,font=font(w,sz),fill=c,anchor='mm',stroke_width=max(2,sz//22),stroke_fill=(22,14,8,255));y+=int(sz*.62)+52
    return trim(shadow(I))
@functools.lru_cache(80)
def label(i):
    _,_,st,a,b=LB[i]
    if st=='title':return text([(a,800,150,GOLD),(b,600,62,WH)]),(960,185)
    if st=='num':return text([(a,800,140,GOLD),(b,600,58,WH)]),(960,205)
    if st=='titleR':return text([(a,800,170,GOLD),(b,600,62,WH)]),(1580,250)
    if st[:3]=='pap':
        I=Image.new('RGBA',(700,300));ImageDraw.Draw(I).text((350,150),a,font=font(800,(54 if b else 56) if st[3]=='L' else (54 if b else 50)),fill=((24,110,52,255) if st[3]=='L' else (178,30,24,255)) if b else (52,36,24,255),anchor='mm')
        return trim(I.rotate(7 if st[3]=='L' else -14,resample=3,expand=True)),((664+17*b,336+41*b) if st[3]=='L' else (948-27*b,312+55*b))
    if st=='vs1':return text([(a,800,84,WH)]),(960,150)
    if st=='vs2':return text([(a,800,112,(120,235,150,255))]),(960,290)
    if st=='vs2r':return text([(a,800,112,(255,112,92,255))]),(960,290)
    if st=='cta':
        I=Image.new('RGBA',(1920,620));D=ImageDraw.Draw(I)
        D.text((960,140),a,font=font(800,108),fill=GOLD,anchor='mm',stroke_width=5,stroke_fill=(22,14,8,255))
        D.text((960,275),'በኮሜንት ንገሩን',font=font(600,64),fill=WH,anchor='mm',stroke_width=3,stroke_fill=(22,14,8,255))
        for x,s,c in((730,'ላይክ',(216,40,52,255)),(1110,'ሰብስክራይብ',(28,132,72,255))):
            w=D.textlength(s,font=font(800,54))/2+56;D.rounded_rectangle((x-w,390,x+w,492),51,fill=c);D.text((x,440),s,font=font(800,54),fill=WH,anchor='mm')
        return trim(shadow(I)),(960,500)
    f1,f2=font(800,72),font(600,44);I=Image.new('RGBA',(1500,300));D=ImageDraw.Draw(I)
    w=max(D.textlength(a,font=f1),D.textlength(b,font=f2) if b else 0);h=190 if b else 124
    D.rounded_rectangle((40,40,40+w+92,40+h),14,fill=(24,16,12,205));D.rectangle((40,40,52,40+h),fill=GOLD)
    D.text((90,40+62),a,font=f1,fill=WH,anchor='lm')
    if b:D.text((90,40+140),b,font=f2,fill=GOLD,anchor='lm')
    s=trim(I);return s,(96+s.shape[1]/2,84+s.shape[0]/2)
@functools.lru_cache(400)
def cap(i,h):
    c=CAP[i][2];I=Image.new('RGBA',(1920,170));D=ImageDraw.Draw(I);f=font(800,66);sp=20
    ws=[D.textlength(w['w'],font=f) for w in c];x=960-(sum(ws)+sp*(len(ws)-1))/2;assert x>60
    for j,(w,l) in enumerate(zip(c,ws)):
        D.text((x,88),w['w'],font=f,fill=GOLD if j==h else WH,anchor='lm',stroke_width=6,stroke_fill=(16,10,6,255));x+=l+sp
    return np.asarray(shadow(I,7,.8)).astype('f4')
def paste(fr,s,cx,cy,o=1,sc=1):
    if sc!=1:s=cv2.resize(s,None,fx=sc,fy=sc,interpolation=1)
    h,w=s.shape[:2];x,y=int(round(cx-w/2)),int(round(cy-h/2));X0,Y0=max(x,0),max(y,0);X1,Y1=min(x+w,W_),min(y+h,H_)
    if X1<=X0 or Y1<=Y0:return
    s=s[Y0-y:Y1-y,X0-x:X1-x];a=s[...,3:]/255*o;R=fr[Y0:Y1,X0:X1];R[:]=R*(1-a)+s[...,2::-1]*a
def frame(n):
    t=n/FPS;i=max(j for j,s in enumerate(SH) if s[0]<=t);X=.42;fr=shot(i,t)
    if i:
        same=SH[i][1]==SH[i-1][1];X=.45 if SH[i][1]=='09' and not same or i==len(SH)-1 else 0
        q=(t-SH[i][0])/X if X else 1
        if q<1:
            q=q*q*(3-2*q);fr=fr*q+shot(i-1,t)*(1-q)
            if SH[i][1]=='09' and not same:fr+=np.array([90,170,235])*math.sin(q*math.pi)*.28
    fr=np.clip(fr,0,255)
    for j,(a,b,st,*_) in enumerate(LB):
        if a<=t<b:
            q=min(1,(t-a)/.4);q=1-(1-q)**3;o=q*min(1,(b-t)/.3);s,(x,y)=label(j)
            if st[:3]=='pap':
                _p=POSE[i][1 if st[3]=='L' else 2];x,y=PP.fwd(_p,x,y);c=CAM[i];g=1-c[3]*.45;x=(x-c[0]+.45*c[4])/(c[2]*g)+W_/2;y=(y-c[1]+.45*c[5])/(c[2]*g)+H_/2
            if st=='tag':paste(fr,s,x-60*(1-q),y,o)
            else:paste(fr,s,x,y,o,.86+.14*q if q<1 else 1)
    for j,(a,b,c) in enumerate(CAP):
        if a<=t<b:
            h=max([k for k,w in enumerate(c) if w['s']-.03<=t],default=0);paste(fr,cap(j,h),960,972,min(1,(t-a)/.1,(b-t)/.1))
    fr*=min(1,.15+t/.5)*min(1,max(0,(DUR-t)/.5))
    return np.clip(fr,0,255).astype('u1')
import os
if os.path.exists('hits.json'):HIT=json.load(open('hits.json'))
PP.DB=list(HIT)
if __name__=='__main__':
    if sys.argv[1]=='s':
        for t in map(float,sys.argv[2:]):cv2.imwrite(f'st_{t:06.2f}.jpg',frame(int(t*FPS)))
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3])
        p=subprocess.Popen(f'ffmpeg -nostdin -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 30 -i - -c:v libx264 -preset veryfast -crf 14 -pix_fmt yuv420p -threads 1 {sys.argv[4]}'.replace('-nostdin ','').split(),stdin=subprocess.PIPE)
        for n in range(a,b):p.stdin.write(frame(n).tobytes())
        p.stdin.close();p.wait()
