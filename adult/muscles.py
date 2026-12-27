"""The big muscles of fore and hind leg on the bones of any pose, each with its own volume: shorter = thicker.
Attachments: Fisher et al. 2009 (foreleg) and 2008 (hind leg), dissections of four red pandas. Weights of the foreleg: Burkholder & Prilutsky 2024, six cats, whose upper arm is as long as ours (9.95 against 10.2 cm).
The same paper gives 231.7 g for the whole hind leg of a cat; its division among the muscles here is an estimate."""
import numpy as np
import poses as P
F,H=np.array(P.FORE,float),np.array(P.HIND,float); unit=lambda v:v/np.linalg.norm(v)
SCALE=1.08                                    # (10.2/9.95)**3
def along(a,b,t,front=0.,side=0.):
    """A place beside the bone a-b: share t of its length, `front` cm in front of it, `side` cm outwards."""
    d=unit(b-a); y=np.array([0,1.,0]); y=unit(y-d*(y@d)); f=np.cross(d,y); f=f*np.sign(f[0]) if abs(f[0])>.2 else f*np.sign(f[2])
    return a+(b-a)*t+f*front+y*side
S,E,W=F[1],F[2],F[3]; K,N=H[1],H[2]
bl=lambda t,f=0.,s=0.:('blade',along(F[0],S,t,f,s)); hu=lambda t,f=0.,s=0.:('arm',along(S,E,t,f,s)); fo=lambda t,f=0.,s=0.:('fore',along(E,W,t,f,s)); ha=lambda x,z,s=0.:('hand',W+[x,s,z])
fe=lambda t,f=0.,s=0.:('thigh',along(H[0],K,t,f,s)); sh=lambda t,f=0.,s=0.:('shin',along(K,N,t,f,s)); pe=lambda x,y,z:('pelvis',H[0]+[x,y,z]); ft=lambda x,z,s=0.:('foot',N+[x,s,z]); ch=lambda x,y,z:('chest',np.array([x,y,z],float)); lo=lambda *p:('loin',np.array(p,float)); mi=lambda *p:('rib',np.array(p,float))
OLE=fo(-.09,-.5); HEEL=('foot',N+np.array([-1.5,0,-.5]))
# name: grams, width/depth of the belly, share of the way where the belly begins and ends, places
FORE={
 'triceps, long head':(22.9,1.0,(0,.88),[bl(.72,-1.0),OLE]),
 'triceps, outer head':(9.0,.8,(0,.88),[hu(.1,-.5,.7),hu(.55,-.8,.9),fo(-.09,-.45,.2)]),
 'triceps, inner heads':(5.6+2.0,.8,(0,.95),[hu(.12,-.5,-.4),fo(-.09,-.45,-.2)]),
 'biceps':(5.9,1.,(.12,.85),[bl(1.0,.6),hu(.12,.8),hu(.75,.9),fo(.14,.25)]),
 'brachialis':(3.5,1.,(0,.9),[hu(.2,-.2,.6),hu(.75,.55,.4),fo(.12,.25)]),
 'supraspinatus':(17.2,.9,(0,.9),[bl(.05,1.0,.2),bl(.6,1.5,.3),hu(.0,.7,.3)]),
 'infraspinatus':(13.2,.6,(0,.9),[bl(.05,-1.0,.3),bl(.6,-.8,.6),hu(.05,.1,.9)]),
 'teres major':(8.5,.8,(0,.9),[bl(.1,-2.2),bl(.5,-1.8),hu(.35,-.2,-.4)]),
 'deltoid':(2.8+3.5,.6,(0,.95),[bl(.7,-.4,.9),bl(.97,.1,1.0),hu(.42,.3,.7)]),
 'latissimus':(26.,.28,(0,.92),[lo(17,3.0,24.5),mi(28,5.0,18.5),hu(.35,-.2,-.5)]),
 'pectorals':(34.,.3,(0,.95),[mi(29,1.4,12.6),ch(34,2.4,13.),hu(.5,.4,-.3)]),
 'extensors of the hand':(12.,.9,(0,.68),[hu(.88,.3,.7),fo(.2,.9,.4),fo(.85,.6),ha(1.6,-.5)]),
 'flexors of the hand':(18.,.9,(0,.68),[hu(.98,-.3,-.4),fo(.2,-.45,-.2),fo(.85,-.4),ha(.6,-.9)]),
}
SIT=pe(-4.6,.4,-1.2)                             # tuber ischiadicum
PAT=sh(-.02,.85)
HIND={
 'gluteals':(26.,.3,(0,.95),[pe(5.0,-1.3,4.2),pe(1.5,-.2,2.6),fe(.12,-.5,.8)]),
 'rectus femoris':(13.,1.,(0,.88),[pe(1.4,0,1.3),fe(.5,1.4),PAT]),
 'vastus':(36.,.95,(0,.9),[fe(.1,.6,.5),fe(.5,1.0,.6),PAT]),
 'biceps femoris':(38.,.5,(0,.9),[SIT,fe(.75,-1.9,1.1),sh(.18,.3,1.0)]),
 'semitendinosus':(14.,.9,(0,.85),[SIT,fe(.8,-2.3,.1),sh(.25,.5,-.5)]),
 'semimembranosus':(26.,.7,(0,.9),[SIT,fe(.8,-1.0,-.7),sh(.05,-.2,-.8)]),
 'adductors, gracilis':(30.,.6,(0,.95),[pe(-1.5,-2.0,-2.0),fe(.7,-.6,-.6)]),
 'sartorius':(12.,.6,(0,.95),[pe(4.0,.3,2.2),fe(.6,2.0,-.2),sh(.08,.9,-.5)]),
 'calf':(26.,1.,(0,.62),[fe(.92,-.7),sh(.3,-1.4),HEEL]),
 'flexors of the toes':(12.,.9,(0,.6),[sh(.1,-.6),sh(.7,-.5),ft(1.5,-1.2)]),
 'shin muscles':(12.,.62,(0,.7),[sh(.08,.2,.5),sh(.75,.2,.3),ft(1.8,.2)]),
}
# Bones that lie right under the skin: half thickness, places.
BONES=dict(fore={'point of the elbow':(.5,[hu(.97),OLE])},hind={'kneecap':(.45,[fe(.97),PAT]),'heel bone':(.55,[ft(0,0),HEEL])})
def frames(b,k):
    g=b.legs[k]; f=g.frames
    return dict(chest=b.chest,loin=b.back[2],rib=b.back[4],blade=f[0],arm=f[1],fore=f[2],hand=f[3]) if k[:4]=='fore' else dict(pelvis=b.pelvis,thigh=f[1],shin=f[2],foot=f[3])
def path(at,n=25):
    """A smooth line through the places (centripetal Catmull-Rom), evenly divided."""
    p=np.array(at)
    if len(p)==2: return p[0]+(p[1]-p[0])*np.linspace(0,1,n)[:,None]
    q=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); out=[]
    for a,b,c,d in zip(q,q[1:],q[2:],q[3:]):
        t=np.linspace(0,1,20,endpoint=False)[:,None]; m1=(c-a)/2; m2=(d-b)/2; lim=np.linalg.norm(c-b); m1*=min(1,lim/np.linalg.norm(m1)); m2*=min(1,lim/np.linalg.norm(m2))
        out.append((2*t**3-3*t**2+1)*b+(t**3-2*t**2+t)*m1+(-2*t**3+3*t**2)*c+(t**3-t**2)*m2)
    x=np.vstack([*out,p[-1:]]); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,s[-1],n),s,x[:,j]) for j in range(3)],1)
def belly(line,grams,flat,part,outward):
    """Rings of the belly; flat<1: wider along the body's surface than deep."""
    s=np.linspace(0,1,len(line)); L=np.linalg.norm(np.diff(line,axis=0),axis=1).sum(); u=np.clip((s-part[0])/(part[1]-part[0]),0,1); r=np.sin(np.pi*u)**.6
    area=grams*SCALE/1.06/max(((r[1:]**2+r[:-1]**2)/2*np.diff(s)).sum()*L,1e-6); a=np.sqrt(area/np.pi/flat); R=np.maximum(a*r,.12)
    d=np.gradient(line,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; o=outward-d*(d@outward)[:,None]; o/=np.linalg.norm(o,axis=1)[:,None]; w=np.cross(d,o); t=np.linspace(0,2*np.pi,16,endpoint=False)
    deep=np.where(r*a>.12,R*flat,.12)
    return line[:,None]+np.cos(t)[None,:,None]*(o*deep[:,None])[:,None]+np.sin(t)[None,:,None]*(w*R[:,None])[:,None], L, a*flat
def posed(b,k):
    m=np.array([1,1 if k[4]=='L' else -1,1.]); fr=frames(b,k); out={}
    top=(b.chest if k[:4]=='fore' else b.pelvis).R[:,1]*m[1]
    for name,(g,flat,part,at) in (FORE if k[:4]=='fore' else HIND).items():
        out[name]=belly(path([fr[f](p*m) for f,p in at]),g,flat,part,top)
    for name,(r,at) in BONES[k[:4]].items():
        line=path([fr[f](p*m) for f,p in at],9); d=line[-1]-line[0]; d/=np.linalg.norm(d); o=top-d*(d@top); o/=np.linalg.norm(o); w=np.cross(d,o); t=np.linspace(0,2*np.pi,16,endpoint=False)
        out[name]=line[:,None]+r*(np.cos(t)[:,None]*o+np.sin(t)[:,None]*w)[None],np.linalg.norm(line[-1]-line[0]),r
    return out
def net(r):
    n,m=r.shape[:2]; i=np.arange(n*m).reshape(n,m); return r.reshape(-1,3),np.stack([i[:-1],np.roll(i,-1,1)[:-1],np.roll(i,-1,1)[1:],i[1:]],-1).reshape(-1,4)

DEEP='pectorals','latissimus','sartorius','adductors, gracilis','semimembranosus','triceps, inner heads','teres major'
def lines(b,k,without=()):
    """Middle line, half depth, half width and axes of every belly of one leg, for the distance below."""
    out=[]
    for name,(r,_,_) in posed(b,k).items():
        if name in without: continue
        c=r.mean(1); u=r[:,0]-c; w=r[:,4]-c; out.append((c,np.linalg.norm(u,axis=1),np.linalg.norm(w,axis=1),u/np.linalg.norm(u,axis=1)[:,None],w/np.linalg.norm(w,axis=1)[:,None]))
    return out
def points(b,k):
    """Points on every muscle and bone right under the skin of one leg, always in the same order."""
    return np.vstack([r[::1 if len(r)<12 else 2,::2].reshape(-1,3) for name,(r,_,_) in posed(b,k).items() if name not in DEEP])
def gap(p,muscles,k=.5,ends=True):
    """Distance from points to the muscles, smoothly joined (below 0 inside), and the way out of them."""
    D=[];N=[]
    for c,a,b,u,w in muscles:
        e=p[:,None]-c[None]; i=(e**2).sum(2).argmin(1); j=np.clip(i,1,len(c)-2); q=np.arange(len(p))
        s=c[j+1]-c[j-1]; t=np.clip(((p-c[j-1])*s).sum(1)/(s*s).sum(1),0,1)*2; f=(t-np.minimum(np.floor(t),1)); lo_=j-1+np.minimum(np.floor(t),1).astype(int); mix=lambda x:x[lo_]+(x[lo_+1]-x[lo_])*(f if x.ndim==1 else f[:,None])
        d=p-mix(c); A,B,U,W=mix(a),mix(b),mix(u),mix(w); x,y=(d*U).sum(1),(d*W).sum(1); z=d-x[:,None]*U-y[:,None]*W; zz=np.linalg.norm(z,axis=1)
        m=np.sqrt((x/A)**2+(y/B)**2+(zz/np.minimum(A,B))**2)+1e-6; l=np.linalg.norm(d,axis=1)+1e-9; g=(x/A**2)[:,None]*U+(y/B**2)[:,None]*W+z/np.minimum(A,B)[:,None]**2; gn=np.linalg.norm(g,axis=1)+1e-9
        D.append((m-1)*m/gn); N.append(g/gn[:,None])
    D=np.array(D);N=np.array(N); low=D.min(0); h=np.exp(-np.clip((D-low)/k,0,40)); h/=h.sum(0)
    n=(h[:,:,None]*N).sum(0); return (h*D).sum(0),n/(np.linalg.norm(n,axis=1)[:,None]+1e-9)
