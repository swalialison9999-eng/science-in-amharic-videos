import cv2,numpy as np,onnxruntime as ort
import cut as C   # sam()
I={k:cv2.imread(f'pup/4{k}.jpg') for k in 'OABC'};Z=np.zeros((756,1344),'u1')
c=(400,30,440,590)
Pts={'A':([(690,110),(680,170),(680,270),(610,300),(600,390),(680,420),(760,300),(780,430),(645,540),(710,540),(590,450),(765,480),(632,588),(725,582),(600,330)],[(520,330),(830,250),(560,200),(690,560),(800,550)]),
'B':([(690,110),(695,170),(680,270),(610,300),(590,390),(680,420),(760,300),(780,430),(632,540),(710,540),(570,450),(765,470),(622,588),(725,582),(660,270)],[(510,330),(830,250),(560,200),(672,560),(800,550)]),
'C':([(690,110),(685,170),(680,270),(575,70),(600,150),(560,330),(500,300),(680,420),(760,300),(780,430),(645,540),(710,540),(765,480),(632,588),(725,582)],[(540,480),(830,250),(520,180),(690,560),(800,550),(500,420)]),
'O':([(690,110),(685,170),(680,270),(535,105),(570,170),(590,330),(570,430),(680,420),(760,300),(780,430),(645,540),(710,540),(765,480),(632,588),(725,582)],[(500,330),(830,250),(520,200),(690,560),(800,550)])}
import shutil
S={}
for k,(p,n) in Pts.items():
    cv2.imwrite(f'img/t{k}.jpg',I[k]);ms,q=C.sam('t'+k,c,p,n);best=max(range(len(ms)),key=lambda j:np.mean([ms[j][(b-c[1])*2,(a-c[0])*2]>0 for a,b in p])-np.mean([ms[j][(b-c[1])*2,(a-c[0])*2]>0 for a,b in n])+.2*q[j])
    m=Z.copy();m[c[1]:c[1]+c[3],c[0]:c[0]+c[2]]=(cv2.resize(ms[best],(c[2],c[3]),interpolation=cv2.INTER_AREA)>0)
    nl,lab,st,_=cv2.connectedComponentsWithStats(m);m=(lab==1+st[1:,4].argmax()).astype('u1')
    # staff: thin stick, drawn by hand
    cv2.line(m,(778,310),(748,588),1,9);cv2.fillPoly(m,[np.array([(690,478),(730,478),(728,566),(754,583),(752,599),(708,599),(695,580),(692,560)])],1);S[k]=m;print(k,best,np.round(q,2),m.sum())
big={k:cv2.dilate(v,np.ones((15,15))) for k,v in S.items()}
plate=I['A'].copy();done=1-big['A']
for k in 'BCO':
    t=(done==0)&(big[k]==0);plate[t]=I[k][t];done[t]=1
hole=1-done;hole=cv2.dilate(hole,np.ones((3,3)))
L=ort.InferenceSession('dl/lama.onnx');nm=[i.name for i in L.get_inputs()]
x,y,w=360,60,620;cr=cv2.resize(plate[y:y+w,x:x+w],(512,512),interpolation=3);mm=(cv2.resize(hole[y:y+w,x:x+w]*1.,(512,512))>.02).astype('f4')
o=L.run(None,{nm[0]:cr[:,:,::-1].astype('f4').transpose(2,0,1)[None]/255,nm[1]:mm[None,None]})[0][0].transpose(1,2,0)[:,:,::-1]
o=cv2.resize(np.clip(o*(255 if o.max()<2 else 1),0,255).astype('f4'),(w,w),interpolation=3);a=cv2.GaussianBlur(hole[y:y+w,x:x+w].astype('f4'),(3,3),0)[...,None]
R=plate[y:y+w,x:x+w];R[:]=np.clip(R*(1-a)+o*a,0,255);cv2.imwrite('pup/4P.png',plate)
out={}
for k in 'ABCO':
    d=cv2.GaussianBlur(np.abs(I[k].astype('f4')-plate).max(2),(0,0),.7);dil=cv2.dilate(S[k],np.ones((9,9)));core=cv2.erode(S[k],np.ones((9,9)))
    m=((dil>0)&(d>26)|(core>0)|((S[k]>0)&(hole>0))).astype('u1');m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3)));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(3,3)))
    nl,lab,st,_=cv2.connectedComponentsWithStats(m);m=(lab==1+st[1:,4].argmax()).astype('u1')
    inv=1-m;nl,lab,st,_=cv2.connectedComponentsWithStats(inv)
    for j in range(1,nl):
        if st[j,4]<60:m[lab==j]=1
    out[k]=(cv2.GaussianBlur(cv2.resize(m*255,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),(0,0),1.5))
# crowd people: separate raised-fist blobs (C against A)
d=cv2.GaussianBlur(np.abs(I['C'].astype('f4')-I['A']).max(2),(0,0),2.2);m=(d>16).astype('u1');m[:365]=0;m[600:]=0;m[big['C']>0]=0;m[big['A']>0]=0;m[:,275:535]=0
m=cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((13,9))),np.ones((9,9)));nl,lab,st,_=cv2.connectedComponentsWithStats(m)
ids=[j for j in range(1,nl) if st[j,4]>350 and not 525<st[j,0]<600];print('people',[(int(st[j,0]),int(st[j,1]),int(st[j,2]),int(st[j,3])) for j in ids])
cw=np.zeros_like(Z)
for q,j in enumerate(ids):cw[lab==j]=q+1
np.savez_compressed('pup/m4.npz',crowd=cw,**out)
v=np.vstack([np.hstack([np.where(out[k][::2,::2,None]>127,I[k],(200,60,200)).astype('u1')[30:620,420:830] for k in 'ABCO'])]);cv2.imwrite('pup/mm.jpg',v)
p2=plate.copy();p2[cw>0]=(p2[cw>0]*.5+np.array([0,0,255])*.5);cv2.imwrite('pup/pp.jpg',p2)
