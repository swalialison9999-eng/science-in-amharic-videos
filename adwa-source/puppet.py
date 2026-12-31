import cv2,numpy as np,math,functools,json,os
S2=2;sm=lambda x:(lambda c:c*c*(3-2*c))(np.clip(x,0,1));sn=math.sin
HT=json.load(open('hits.json')) if os.path.exists('hits.json') else []
@functools.lru_cache(4)
def masks():
    z=np.load('pup/masks.npz');return {n:z[n] for n in z.files}
# local time of a scene drives everything, t is film time
def strike(t,h0,amp):   # wind-up then fast hit, spring back
    v=0
    for h in h0:
        x=t-h
        if -.16<x<0:v=max(v,((x+.16)/.16)**2)
        elif 0<=x<.30:v=max(v,(1-x/.30)**2)
    return amp*v
def beats(t0,t1,step,off):
    n=np.arange(t0+off,t1,step*2);return list(n)
# part: mask, base pivot, base taper px, angle, (bend point, direction, length, angle), stretch along dir, dx,dy
def parts(k,t,T0,T1):
    u=t-T0
    if k=='03':
        tap=max(0,sn(u*7.5))**2*(1 if (u%3.4)<1.7 else .12);an=1.3*sn(t*9)*(.4+.6*(sn(t*1.3)>0))
        return [('03_mh',(795,262),0,1.6*sn(t*1.5)+.8*sn(t*3.3),None,0,0,.8*sn(t*2.2)),
          ('03_pl',(622,436),0,1.1*sn(t*1.7)+.35*an,None,0,0,0),('03_pr',(968,415),0,-1.4*sn(t*1.45+1)-.4*an,None,0,0,0),
          ('03_ph',(500,288),0,1.9*sn(t*1.25+2)+.7*sn(t*2.9),None,0,0,.7*sn(t*2)),
          ('03_pa',(458,425),30,-3.2+5.5*tap,((497,398),(.87,-.38),30,3*tap),.12,0,0)]
    if k=='04':
        P=[('04_ar',(622,222),36,5.5*sn(u*3.0),((548,138),(-.45,-.89),26,11*sn(u*3.0-.7)),0,0,0),('04_fl',(640,200),0,0,None,0,0,0),
          ('04_mh',(690,196),0,1.6*sn(u*1.5-.5)+1.0*sn(u*3.0-.4),None,0,0,.7*sn(u*3))]
        for n,p,a,o in(('04_s1',(325,490),48,0),('04_s2',(384,489),46,1),('04_s3',(443,481),36,0),('04_s4',(497,473),46,1)):
            v=strike(t,DB[o::2],1);P.append((n,p,0,a*v-5*(1-v),None,0,0,6*v))
        return P
    return [('12_mh',(552,228),0,1.5*sn(t*1.6)+.6*sn(t*3.1),None,0,0,.8*sn(t*2)),
      ('12_ar',(622,262),36,3.6*sn(t*5),((705,168),(.38,-.92),28,13*sn(t*5-.8)),0,0,0),('12_fl',(620,240),0,0,None,0,0,0),
      ('12_th',(792,258),0,1.8*sn(t*1.45+1.5)+.6*sn(t*2.8),None,0,0,.8*sn(t*2.1+1)),
      ('12_ta',(906,286),26,9*sn(t*5.5+1),((918,245),(.3,-.95),24,9*sn(t*5.5+.3)),0,0,0)]
DB=[]
def back(p,X,Y):
    n,(px,py),tp,a,bend,st,dx,dy=p;x=X-dx-px;y=Y-dy-py
    if tp:a=a*sm(np.hypot(x,y)/tp)
    a=np.radians(a);c,s=np.cos(a),np.sin(a);x,y=c*x+s*y+px,-s*x+c*y+py
    if bend:
        (bx,by),(ux,uy),L,b=bend;qx,qy=x-bx,y-by;vx,vy=qx,qy
        for _ in range(3):
            w=np.radians(b*sm((vx*ux+vy*uy)/L+.5));c,s=np.cos(w),np.sin(w);vx,vy=c*qx+s*qy,-s*qx+c*qy
        x,y=vx+bx,vy+by
    if st:
        ux,uy=bend[1];l=np.maximum(0,(x-px)*ux+(y-py)*uy);e=l*(1-1/(1+st));x,y=x-e*ux,y-e*uy
    return x,y
def fwd(p,x,y):   # where a drawn point goes (rigid parts only)
    n,(px,py),tp,a,*_,dx,dy=p;a=math.radians(a);x-=px;y-=py;return math.cos(a)*x-math.sin(a)*y+px+dx,math.sin(a)*x+math.cos(a)*y+py+dy
# eyes: pupil original offset handled by repainting; (scene face index)->look function
def look(k,f,t):
    g=lambda v,q:float(np.interp(v%q[-1][0],[a for a,_ in q],[b for _,b in q]))
    if k=='03':return (g(t,[(0,.45),(1.5,.45),(1.62,-.1),(2.3,-.1),(2.42,.45),(3.6,.45)]),.05) if f==0 else (g(t,[(0,-.5),(1.1,-.5),(1.22,.5),(2.4,.5),(2.52,-.5),(3.0,-.5)]),.33)
    if k=='04':return g(t,[(0,-.4),(1.2,-.4),(1.32,.35),(2.4,.35),(2.52,-.4),(3,-.4)]),.05
    return (g(t+f,[(0,.4),(1.6,.4),(1.72,-.35),(2.7,-.35),(2.82,.4),(3.6,.4)]),.1)
PR={'03':5.0,'04':4.0,'12':5.0};EYE=(20,22,28)
def eyes(im,k,lids,t):
    q=4
    for f,fc in enumerate(lids):
        lx,ly=look(k,f,t)
        for X,Y,RX,RY,_ in fc:
            rx,ry=RX-3.2,RY-3.2;x0,y0=int(X-RX-2),int(Y-RY-2);R=im[y0:int(Y+RY+3),x0:int(X+RX+3)];h,w=R.shape[:2]
            yy,xx=np.mgrid[0:h,0:w];e=np.hypot((xx+x0-X)/rx,(yy+y0-Y)/ry);wh=np.clip((1-e)*rx*.6,0,1)[...,None]
            p=PR[k]*S2*.86;cx,cy=X+lx*(rx-p*.8),Y+ly*(ry-p*.8);d=np.hypot(xx+x0-cx,yy+y0-cy);pu=np.clip(p-d+.5,0,1)[...,None]
            hl=np.clip(p*.26-np.hypot(xx+x0-cx-p*.3,yy+y0-cy+p*.35)+.5,0,1)[...,None]
            c=np.array([250,251,252.])*(1-pu)+np.array(EYE)*pu;c=c*(1-hl)+245*hl;R[:]=R*(1-wh)+c*wh
MO={'03':(794,233,17,9),'04':(674,181,12,8)}
def mouth(im,k,t,T0):
    if k not in MO:return
    x,y,rx,ry=MO[k];v=.5+.5*sn(t*13)*sn(t*4.7+1);o=.45+.85*v if k=='04' else .4+.75*v*(sn(t*1.4)>-.3)
    x0,y0,x1,y1=[int(v*2) for v in(x-rx*2.2,y-ry*3,x+rx*2.2,y+ry*3)];Y,X=np.mgrid[y0:y1,x0:x1].astype('f4')
    r=np.hypot((X-x*2)/(rx*4),(Y-y*2)/(ry*5.4));w=sm((1-r)*1.6);s=1+(1/o-1)*w*sm(1.35-np.abs(Y-y*2)/(ry*2.6))
    im[y0:y1,x0:x1]=cv2.remap(im,X,(Y-y*2)*s+y*2,1)
def pose(k,im,D,plate,pd,lids,t,T0,T1,closers=()):
    src=im.copy();mouth(src,k,t,T0);eyes(src,k,lids,t)
    for fn,q,b in closers:fn(src,q,b)
    out=plate.copy();dep=pd.copy();M=masks();P=parts(k,t,T0,T1)
    for p in P:
        m=M[p[0]];x0,y0,x1,y1=box(p[0]);g=52 if p[4] or 's' in p[0][3:] else 14;x0,y0=max(0,x0-g),max(0,y0-g);x1,y1=min(2688,x1+g),min(1512,y1+g)
        Y,X=np.mgrid[y0:y1:2,x0:x1:2].astype('f4');bx,by=back(p,X/2,Y/2);bx=cv2.resize(bx.astype('f4'),(x1-x0,y1-y0))*2;by=cv2.resize(by.astype('f4'),(x1-x0,y1-y0))*2
        # resize is centre aligned: undo the half-sample shift
        bx-=.5;by-=.5
        a=cv2.remap(m,bx,by,1,borderValue=0)[...,None]/255.;c=cv2.remap(src,bx,by,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        R=out[y0:y1,x0:x1];R[:]=np.clip(R*(1-a)+c*a+.5,0,255)
        hx,hy=x0//2,y0//2;sh=dep[hy:hy+(y1-y0)//2,hx:hx+(x1-x0)//2];a2=a[::2,::2,0][:sh.shape[0],:sh.shape[1]];dd=cv2.remap(D,bx[::2,::2]/2,by[::2,::2]/2,1)[:sh.shape[0],:sh.shape[1]]
        sh[:]=sh*(1-a2)+dd*a2
    return out,cv2.GaussianBlur(cv2.dilate(dep,np.ones((7,7))),(0,0),1.6),P
@functools.lru_cache(40)
def box(n):
    ys,xs=np.where(masks()[n]>4);return xs.min()//2*2,ys.min()//2*2,xs.max()//2*2+2,ys.max()//2*2+2
