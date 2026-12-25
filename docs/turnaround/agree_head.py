"""Usage: agree_head.py   compares the outline of the head surface with the outline drawn in each view, and the sections with each other."""
import numpy as np, panda as A, surface as U
import earmove
earmove.place()                                 # the drawings show the ears at rest
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
def outline(view):
    i,j,_=A.VIEWS[view]; out=[]
    for v,t in U.solids():
        c=U.CENTRE if v is U.solids()[0][0] else v.mean(0); q=v[:,[i,j]]; d=q-c[[i,j]]; a=np.arctan2(d[:,1],d[:,0]); r=np.hypot(*d.T)
        b=np.linspace(-np.pi,np.pi,721); k=np.clip(np.digitize(a,b)-1,0,719); R=np.zeros(720); np.maximum.at(R,k,r); m=(b[1:]+b[:-1])/2
        ok=R>0; R=np.interp(m,m[ok],R[ok],period=2*np.pi); p=Polygon(c[[i,j]]+np.c_[R*np.cos(m),R*np.sin(m)]).buffer(0); out.append(p)
    return unary_union(out)
for view in ('front','side','top'):
    i,j,_=A.VIEWS[view]; g=outline(view); h=A.head(view); h=unary_union([Polygon(np.array(x.exterior.coords)-A.HEAD[[i,j]]) for x in getattr(h,'geoms',[h])])
    p=np.array(h.exterior.coords); line=LineString(p); s=np.arange(0,line.length,.15); r=[]
    for a in s:
        q=line.interpolate(a); r.append((q.x,q.y,(g.exterior.distance(q))*(1 if g.contains(q) else -1)*10))
    r=np.array(r); keep=r[:,0]>.5 if view!='front' else r[:,0]>-99; r=r[keep]; k=abs(r[:,2]).argmax()
    print(f'{view:6s} outline of the surface against the drawn one, mm: mean {abs(r[:,2]).mean():.1f} max {abs(r[:,2]).max():.1f} at {r[k,:2].round(1)}')
from itertools import product
worst=0
for x,z in product((14.6,13.2,12.35,10.5,8.3,5.5),(-3,-4.55,-7.2)):
    a=U.cut(0,x).intersection(LineString([(-20,z),(20,z)])).bounds; b=U.cut(2,z).intersection(LineString([(x,-20),(x,20)])).bounds
    if a and b and not np.isnan(a[0]): worst=max(worst,abs(a[2]-b[3]),abs(a[0]-b[1]))
print('two cuts where they cross, largest difference mm %.3f'%(worst*10))
