import cv2,numpy as np,onnxruntime as ort,sys
M=np.load('pup/masks.npz');S=ort.InferenceSession('dl/lama.onnx');nm=[i.name for i in S.get_inputs()]
G={'03':[['03_ph'],['03_pa'],['03_mh'],['03_pl'],['03_pr']],'04':[['04_ar'],['04_mh'],['04_s1','04_s2'],['04_s3','04_s4']],'12':[['12_mh'],['12_ar'],['12_th'],['12_ta']]}
for k,gs in G.items():
    im=cv2.imread(f'img/{k}.jpg');d=cv2.imread(f'img/{k}_d.png',-1);U=np.zeros(im.shape[:2],'u1');out=im.copy()
    for g in gs:
        m=np.zeros(U.shape,'u1')
        for n in g:m=cv2.max(m,cv2.resize(M[n],(1344,756),interpolation=cv2.INTER_AREA))
        m=cv2.dilate((m>8).astype('u1'),np.ones((7,7)));U|=m
        ys,xs=np.where(m);w=int(min(756,max(256,1.7*max(np.ptp(xs),np.ptp(ys)))));x=int(np.clip(xs.mean()-w/2,0,1344-w));y=int(np.clip(ys.mean()-w/2,0,756-w))
        c=cv2.resize(out[y:y+w,x:x+w],(512,512),interpolation=cv2.INTER_AREA if w>512 else cv2.INTER_CUBIC);mm=(cv2.resize(m[y:y+w,x:x+w]*1.0,(512,512))>.02).astype('f4')
        o=S.run(None,{nm[0]:c[:,:,::-1].astype('f4').transpose(2,0,1)[None]/255,nm[1]:mm[None,None]})[0][0].transpose(1,2,0)[:,:,::-1]
        o=cv2.resize(np.clip(o*(255 if o.max()<2 else 1),0,255).astype('f4'),(w,w),interpolation=cv2.INTER_CUBIC)
        a=cv2.GaussianBlur(m[y:y+w,x:x+w].astype('f4'),(3,3),0)[...,None];out[y:y+w,x:x+w]=np.clip(out[y:y+w,x:x+w]*(1-a)+o*a,0,255)
    SK={'04':[('04_ar',202),('04_mh',172)],'12':[('12_mh',205),('12_ar',205),('12_th',242),('12_ta',272)],'03':[('03_ph',262)]}[k]
    H=np.zeros(U.shape,'u1');near=np.zeros(U.shape,'u1')
    for n,l in SK:
        m=cv2.dilate((cv2.resize(M[n],(1344,756),interpolation=cv2.INTER_AREA)>8).astype('u1'),cv2.getStructuringElement(2,(13,13)));m[l:]=0;H|=m
    ker=cv2.getStructuringElement(2,(9,9))
    allm=np.zeros(U.shape,'u1')
    for n in M.files:
        if n[:2]==k:allm|=(cv2.resize(M[n],(1344,756),interpolation=cv2.INTER_AREA)>8).astype('u1')
    know=((H==0)&(cv2.dilate(allm,np.ones((9,9)))==0)).astype('f4')
    # dark pixels are clothes/outlines, never sky or wall
    if k!='03':know*=(im.min(2)>95)
    else:know*=(im.max(2)>120)
    f=im.astype('f4');acc=np.zeros_like(f);wt=np.zeros(U.shape,'f4')
    for sg,q in((4,1),(9,1e-2),(20,1e-4),(45,1e-6)):
        acc+=q*cv2.GaussianBlur(f*know[...,None],(0,0),sg);wt+=q*cv2.GaussianBlur(know,(0,0),sg)
    h=acc/(wt[...,None]+1e-12);h+=np.random.default_rng(1).normal(0,1.2,U.shape)[...,None]
    a=cv2.GaussianBlur(H.astype('f4'),(5,5),0)[...,None]*1.;out=np.clip(out*(1-a)+h*a,0,255).astype('u1')
    cv2.imwrite(f'pup/{k}_p.png',out);cv2.imwrite(f'pup/{k}_pd.png',cv2.inpaint((d//257).astype('u1'),U,5,cv2.INPAINT_TELEA).astype('u2')*257)
