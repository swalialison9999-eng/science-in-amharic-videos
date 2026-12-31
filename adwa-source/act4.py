# scene 4: pose-to-pose animation from four drawings of the same moment
import cv2,numpy as np,math,functools,json
sn=math.sin;sm=lambda x:(lambda c:c*c*(3-2*c))(np.clip(x,0,1))
HT=json.load(open('hits.json'));TB=32.02;TC=32.76
F=lambda k:f'pup/4{k}.jpg'
@functools.lru_cache(1)
def data():
    z=np.load('pup/m4.npz');m={k:z[k].astype('f4')/255 for k in 'ABCO'}
    g=np.zeros((1512,2688),'f4');cv2.rectangle(g,(2*445,2*556),(2*768,2*611),1,-1);g=cv2.GaussianBlur(g,(0,0),5)
    for k in m:m[k]=np.maximum(m[k],g)
    cr=cv2.resize(z['crowd'],(2688,1512),interpolation=0);P=[]
    for i in range(1,cr.max()+1):
        ys,xs=np.where(cr==i);x0,x1,y0,y1=max(0,xs.min()-8),xs.max()+9,ys.min()-8,ys.max()+9
        P.append((x0,x1,y0,y1,cv2.GaussianBlur((cr[y0:y1,x0:x1]==i).astype('f4'),(0,0),2.5)[...,None]))
    d=cv2.imread('img/04_d.png',-1).astype('f4')/65535;u=(cv2.resize(np.maximum.reduce([m[k] for k in 'ABCO']),(1344,756))>.02).astype('u1')
    pd=cv2.inpaint((d*255).astype('u1'),cv2.dilate(u,np.ones((9,9))),5,cv2.INPAINT_TELEA).astype('f4')/255
    def pl(p):
        q=np.zeros((1512,2688),'u1');cv2.fillPoly(q,[(np.array(p)*32).astype('i4')],255,cv2.LINE_AA,4);return q.astype('f4')/255
    A=pl([(552,42),(599,42),(599,92),(608,130),(613,151),(615.5,161),(617,178),(620,197),(624,211),(631,226),(637,233),(628,240),(620,231),(593,195),(576,178),(568,165),(555,118),(558,100),(552,70)])*m['C']
    K=pl([(614,157),(622,158),(632,168),(642,178),(662,190),(672,210),(668,222),(655,231),(642,234),(633,229),(624,214),(619,196),(616.5,178)])*m['C']
    yy,xx=np.mgrid[0:1512,0:2688];ba=np.clip((np.hypot(xx/2-627,yy/2-212)-19)/2,0,1)
    m['arm']=A;m['flap']=K;m['Cb']=m['C']*(1-A*ba)
    return m,P,pd,float(np.median(d[300:480,650:730]))
def drum(t,sh):   # state per drummer: up / hit / rest
    for h in HT:
        x=t-h-sh
        if -.04<=x<.10:return 'B'
        if .10<=x<.15:return 'O'
    nx=[h+sh-t for h in HT if h+sh>t]
    return 'O' if nx and nx[0]<.075 else 'A'
def rot(X,Y,px,py,a,w):
    a=np.radians(-a*w);c,s=np.cos(a),np.sin(a);x=X-px;y=Y-py;return c*x-s*y+px,s*x+c*y+py
def pose(t,load):
    m,P,pd,md=data();L=lambda k:load('04',F(k))[0]
    out=load('04','pup/4P.png')[0].copy()
    for (x0,x1),sh in(((536,796),0),((796,1066),.0)):
        k=drum(t,sh) if x0<700 else drum(t+.0,.0)
        if x0>700 and t>33.4:k=drum(t,.07)
        src=L(k);y0,y1=600,1100;a=np.ones((1,x1-x0,1),'f4')
        a[0,:6,0]=np.linspace(0,1,6);a[0,-6:,0]=np.linspace(1,0,6)
        # only take it where Menelik's cape does not cover the drawing
        R=out[y0:y1,x0:x1];aa=a*(1-np.minimum(1,cv2.GaussianBlur(cv2.dilate(m[k][y0:y1,x0:x1],np.ones((9,9))),(0,0),2)*1.6))[...,None];R[:]=R*(1-aa)+src[y0:y1,x0:x1]*aa
    if t>33.0:
        C=L('C')
        for i,(x0,x1,y0,y1,a) in enumerate(P):
            ph=(i*.37)%1;up=t>33.05+.45*ph and ((t*1.67+ph)%1)<.68
            if up:
                R=out[y0:y1,x0:x1];b=a*(1-np.minimum(1,2*m['C'][y0:y1,x0:x1,None]));R[:]=R*(1-b)+C[y0:y1,x0:x1]*b
    # crowd hop
    A=(1.3 if t<33 else 4.2)*2;y0,y1=690,1200;Y,X=np.mgrid[y0:y1:4,0:2688:4].astype('f4')
    ph=1.7*np.sin(X*.011)+2.3*np.sin(X*.0047+1);hop=np.abs(np.sin(t*5.23+ph));w=sm((Y-y0)/70)*sm((y1-Y)/170)
    q=1-(sm((X-520)/60)*sm((1130-X)/60)*.75+sm((X-1500)/60)*sm((2140-X)/60)*sm((Y-940)/60)*.9);My=cv2.resize(Y+A*hop*w*q,(2688,y1-y0));Mx=cv2.resize(X,(2688,y1-y0))
    out[y0:y1]=cv2.remap(out,Mx-1.5+0,My-1.5,1,borderMode=cv2.BORDER_REFLECT)
    # Menelik
    k='A' if t<TB else 'B' if t<TC-.05 else 'C';u=t-(0 if k=='A' else TB if k=='B' else TC-.05)
    rx0,rx1,ry0,ry1=400,860,10,625;Y,X=np.mgrid[ry0:ry1:2,rx0:rx1:2].astype('f4');X0,Y0=X,Y
    st=1+.006*sn(t*3.2);lean=.6*sn(t*2.1);arm=0;fist=(0,0);cape=1.5
    pop=lambda u,a,d=9,w=22:a*math.exp(-u*d)*math.cos(u*w)
    if k=='A':
        z=max(0,1-(TB-t)/.14) if t<TB else 0;st-=.045*z;lean-=1.5*z
    if k=='B':
        st+=pop(u,.05);lean+=pop(u,3.5);sh=abs(sn((t-TB)*13));fist=(3*sn(t*26)*.6,-9*sh+2);lean+=1.4*sn(u*13+.5)
        z=max(0,1-(TC-.05-t)/.13);st-=.05*z;lean-=3*z;fist=(fist[0]-4*z,fist[1]+12*z);cape=3
    if k=='C':
        st+=pop(u,.06);lean+=pop(u,-4)
        e=min(1,u/.17);arm=-62*(1-e)**2+(0 if u<.17 else 9*math.exp(-(u-.17)*8)*sn((u-.17)*24))
        if u>.5:arm+=9*sn((u-.5)*10.47)*min(1,(u-.5)/.3)-2;st+=.014*sn((u-.5)*10.47);lean+=1.0*sn(u*5.2)
        cape=9
    # body: stretch and lean around the feet (inverse map)
    h=(600-Y);Y=600-h/st;X=X-(math.tan(math.radians(lean))*np.maximum(0,600-Y)*sm((600-Y)/250));X=(X-690)*(1+(st-1)*.6)+690
    if fist!=(0,0):
        w=sm(1.5-np.hypot((X-655)/42,(Y-272)/34));X=X-fist[0]*w;Y=Y-fist[1]*w
    r=np.clip((628-X)/170,0,1)*sm((Y-215)/50)*sm((560-Y)/60)
    if k!='C':r=r*sm((Y-330)/120)
    X=X+cape*r*np.sin(Y*.035-t*7)*.7;Y=Y+cape*r*np.sin(X*.045+t*9.5)
    r2=np.clip((X-745)/50,0,1)*sm((Y-380)/90);X=X+(1.2+cape*.12)*r2*np.sin(t*5+Y*.03)
    if k in 'BC':
        mx,my=(703,184) if k=='B' else (684,182);v=.5+.5*sn(t*19)*sn(t*6.1);o=(.55+.75*v) if k=='B' else (.62+.5*v)
        w=sm((1-np.hypot((X-mx)/26,(Y-my)/26))*1.7);Y=Y+(Y-my)*(1/o-1)*w
    X=X.astype('f4');Y=Y.astype('f4');H,W=(ry1-ry0)*2,(rx1-rx0)*2;bx=cv2.resize(X,(W,H))*2-.0;by=cv2.resize(Y,(W,H))*2-.0
    bx-=1.5;by-=1.5
    a=cv2.remap(m['Cb' if k=='C' else k],bx,by,1,borderValue=0)[...,None];c=cv2.remap(L(k),bx,by,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    R=out[ry0*2:ry1*2,rx0*2:rx1*2];R[:]=np.clip(R*(1-a)+c*a+.5,0,255)
    if k=='C':
        M=0;N=8 if u<.17 else 1;acc=0;al=0
        for q in range(N):   # motion blur on the fast swing
            an=arm if N==1 else -62*(1-min(1,(u+q*.0035)/.17))**2
            ax,ay=[v.astype('f4') for v in rot(bx,by,1255,424,an,1.)];aa=cv2.remap(m['arm'],ax,ay,1,borderValue=0)[...,None]
            acc=acc+aa*cv2.remap(L('C'),ax,ay,1,borderMode=cv2.BORDER_REPLICATE);al=al+aa
        R[:]=np.clip(R*(1-al/N)+acc/N+.5,0,255);fa=cv2.remap(m['flap'],bx,by,1,borderValue=0)[...,None];R[:]=np.clip(R*(1-fa)+c*fa+.5,0,255);a=np.maximum(a,al/N)
    D=pd.copy();a1=cv2.resize(a[...,0],(rx1-rx0,ry1-ry0));q=D[ry0:ry1,rx0:rx1];a1=a1*np.clip((590-np.arange(ry0,ry1))/60,0,1)[:,None];q[:]=q*(1-a1)+md*a1
    return out,cv2.GaussianBlur(cv2.dilate(D,np.ones((7,7))),(0,0),1.6)
