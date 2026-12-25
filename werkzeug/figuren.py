"""Figuren aus Abstandsfunktionen: Koerper, Kopf, Haare, Kleidung mit Falten. Bindepose: Arme .8 rad ab, Beine .1 rad."""
import numpy as np, struct, json, sys, time
from numba import njit, prange
from skimage.measure import marching_cubes
import fast_simplification as fs
from math import *
TA,TL=.8,.1
rng=np.random.default_rng(5); G=rng.random((32,32,32)).astype(np.float32)
@njit(cache=True,fastmath=True)
def noi(x,y,z):
    xi=int(floor(x));yi=int(floor(y));zi=int(floor(z));fx=x-xi;fy=y-yi;fz=z-zi
    fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);fz=fz*fz*(3-2*fz);r=0.
    for a in range(2):
        for b in range(2):
            for c in range(2):
                r+=G[(xi+a)&31,(yi+b)&31,(zi+c)&31]*(fx if a else 1-fx)*(fy if b else 1-fy)*(fz if c else 1-fz)
    return r
@njit(cache=True)
def ss(a,b,x):
    t=min(1.,max(0.,(x-a)/(b-a)));return t*t*(3-2*t)
@njit(cache=True)
def smin(a,b,k):
    h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25
@njit(cache=True)
def smax(a,b,k): return -smin(-a,-b,k)
@njit(cache=True)
def ell(x,y,z,a,b,c):
    k0=sqrt((x/a)**2+(y/b)**2+(z/c)**2)+1e-9;k1=sqrt((x/a/a)**2+(y/b/b)**2+(z/c/c)**2)+1e-9;return k0*(k0-1)/k1
@njit(cache=True)
def cap(px,py,pz,ax,ay,az,bx,by,bz,ra,rb):
    dx=bx-ax;dy=by-ay;dz=bz-az;t=((px-ax)*dx+(py-ay)*dy+(pz-az)*dz)/(dx*dx+dy*dy+dz*dz);t=min(1.,max(0.,t))
    return sqrt((px-ax-dx*t)**2+(py-ay-dy*t)**2+(pz-az-dz*t)**2)-(ra+(rb-ra)*t)
@njit(cache=True)
def rbox(x,y,z,a,b,c,r):
    qx=abs(x)-a+r;qy=abs(y)-b+r;qz=abs(z)-c+r
    return sqrt(max(qx,0.)**2+max(qy,0.)**2+max(qz,0.)**2)+min(max(qx,max(qy,qz)),0.)-r
@njit(cache=True)
def lerp(t,xs,ys):
    if t<=xs[0]: return ys[0]
    for i in range(1,len(xs)):
        if t<=xs[i]:
            u=(t-xs[i-1])/(xs[i]-xs[i-1]);u=u*u*(3-2*u)*.6+u*.4;return ys[i-1]+(ys[i]-ys[i-1])*u
    return ys[-1]
TY=np.array([.80,.86,.93,1.02,1.10,1.20,1.30,1.38,1.44,1.475,1.50]);TA_=np.array([.10,.150,.170,.160,.150,.156,.170,.168,.128,.080,.058]);TB=np.array([.06,.098,.114,.106,.099,.106,.118,.108,.082,.064,.056]);TC=np.array([0,-.006,-.010,-.002,.002,.004,.004,-.004,-.010,-.012,-.012])
@njit(cache=True,fastmath=True)
def torso(x,y,z,o,hem):
    """Rumpf mit Zugabe o; hem = zusaetzliche Weite nach unten"""
    e=o+hem*ss(1.32,.92,y)
    a=lerp(y,TY,TA_)+e;b=lerp(y,TY,TB)+e;c=lerp(y,TY,TC);u=abs(x)/a;v=abs(z-c)/b;n=2.35
    r=(u**n+v**n)**(1/n);g=sqrt((x/a/a)**2+((z-c)/b/b)**2)/(sqrt(u*u+v*v)+1e-6)+1e-6
    d=(r-1)/max(g,1/a*.9)
    return max(d,max(y-1.50,.80-y))
SA,CA=sin(TA),cos(TA)
@njit(cache=True)
def armlok(ax,y,z):
    """entlang des Arms t, quer q (aussen positiv), z"""
    x=ax-.198;yy=y-1.395;t=x*SA-yy*CA;q=x*CA+yy*SA;return t,q,z
UT=np.array([-.03,.0,.08,.16,.24,.28,.33,.40,.50,.545,.58]);UR=np.array([.060,.061,.056,.053,.044,.0415,.0455,.0435,.0325,.027,.027])
@njit(cache=True,fastmath=True)
def arm(ax,y,z,o):
    t,q,w=armlok(ax,y,z);r=lerp(t,UT,UR)+o
    bz=.008*exp(-((t-.13)/.07)**2);e=sqrt((q*1.03)**2+((w-bz)*(1.0+.12*ss(.42,.53,t)*-1))**2)-r
    e=max(e*.96,max(-.03-t,t-.56))
    dl=ell(ax-.190,y-1.396,z+.002,.062+o,.070+o,.060+o)
    return smin(e,dl,.04)
SL,CL=sin(TL),cos(TL)
@njit(cache=True)
def beinlok(ax,y,z):
    x=ax-.092;yy=y-.93;return x*SL-yy*CL,x*CL+yy*SL,z
LT=np.array([-.02,.06,.16,.28,.38,.43,.50,.58,.68,.78,.85,.88]);LR_=np.array([.086,.090,.084,.070,.059,.054,.054,.058,.050,.038,.035,.036]);LZ=np.array([-.006,-.004,.004,.008,.006,.004,-.006,-.016,-.014,-.008,-.004,-.004])
@njit(cache=True,fastmath=True)
def bein(ax,y,z,o):
    t,q,w=beinlok(ax,y,z);r=lerp(t,LT,LR_)+o;c=lerp(t,LT,LZ)
    return max((sqrt(q*q+(w-c)**2)-r)*.96,max(-.04-t,t-.87))
@njit(cache=True,fastmath=True)
def hals(x,y,z): return cap(x,y,z,0,1.44,-.016,0,1.60,.004,.062,.055)
@njit(cache=True,fastmath=True)
def rumpf(ax,y,z,o,hem):
    d=torso(ax,y,z,o,hem)
    d=smin(d,cap(ax,y,z,.03,1.488,-.014,.172,1.412,-.006,.042+o*.8,.047+o*.8),.05)
    d=smin(d,ell(ax-.078,y-1.315,z-.082,.082+o,.062+o,.045+o),.04)
    d=smin(d,ell(ax-.080,y-1.32,z+.080,.080+o,.10+o,.040+o),.05)
    d=smin(d,ell(ax-.075,y-.895,z+.062,.086+o,.080+o,.070+o),.05)
    return d
@njit(cache=True,fastmath=True)
def koerper(x,y,z,o):
    ax=abs(x);d=rumpf(ax,y,z,o,0.);d=smin(d,arm(ax,y,z,o),.045);d=smin(d,bein(ax,y,z,o),.03);return smin(d,hals(x,y,z)-o,.035)
# ---- Falten: gestreckte Rauschkaemme
@njit(cache=True,fastmath=True)
def kamm(a,b,c,p):
    n=noi(a,b,c)*.7+noi(a*2.1+7,b*2.1+3,c*2.1)*.3;r=1-abs(2*n-1)*1.5;r=max(r,0.);return r**p
@njit(cache=True,fastmath=True)
def hemdfalten(x,y,z,k):
    """vertikal fallende Falten am Saum, Zugfalten von der Achsel, Stauchung an der Taille"""
    ph=atan2(x,z+.02);w1=ss(1.24,.94,y)
    f=.0085*w1*(kamm(ph*3.2+noi(x*6,y*5,z*6)*.9,y*2.2,3.3,1.6)-.35)
    ax=abs(x);u=(ax*.72+(y-1.0)*.69);v=(ax*.69-(y-1.0)*.72);zug=ss(.05,.13,ax)*ss(1.05,1.22,y)*ss(1.42,1.33,y)
    f+=.0060*zug*(kamm(v*26+noi(x*7,y*7,z*7)*1.2,u*4.5,z*4+(9. if x>0 else 2.),1.5)-.3)
    t=ss(1.0,1.08,y)*ss(1.24,1.14,y);f+=.0048*t*(kamm(y*24+x*9*(1 if x>0 else -1)+noi(x*9,y*9,z*9)*1.6,ph*2.0,6.1,1.5)-.3)
    f+=.0022*(noi(x*13,y*9,z*13)-.5);return f*k
@njit(cache=True,fastmath=True)
def armfalten(x,y,z,k,ell_):
    t,q,w=armlok(abs(x),y,z);ph=atan2(w,q);s=5. if x>0 else 11.
    f=.0045*ss(.02,.08,t)*(kamm(t*30+ph*.9+noi(x*9,y*9,z*9)*1.4,ph*1.4+s,2.2,1.5)-.3)
    f+=ell_*.0075*exp(-((t-.285)/.055)**2)*(kamm(t*36+ph*.6,ph*1.6+s,8.,1.4)-.3)
    f+=ell_*.0070*ss(.40,.50,t)*(kamm(t*40+ph*.5,ph*1.3+s,4.,1.4)-.3);return f*k
@njit(cache=True,fastmath=True)
def hosenfalten(x,y,z,k,lang):
    ax=abs(x);t,q,w=beinlok(ax,y,z);ph=atan2(w,q);s=3. if x>0 else 17.
    f=.0070*exp(-((t-.03)/.09)**2)*ss(.20,.02,ax)*(kamm((y*.8+ax*.75)*24+noi(x*8,y*8,z*8),ax*6+s,z*5,1.4)-.3)
    f+=.0060*ss(.08,.25,t)*(kamm(ph*1.9+noi(x*6,y*4,z*6)*.8+s,t*3.2,1.1,1.6)-.35)
    f+=lang*.0085*exp(-((t-.45)/.07)**2)*(kamm(t*27+ph*.7,ph*1.3+s,5.,1.4)-.3)
    f+=lang*.0120*ss(.68,.80,t)*(kamm(t*30+ph*.5+noi(x*9,y*9,z*9),ph*1.2+s,7.,1.3)-.3);return f*k
# ---- Teile
@njit(cache=True,fastmath=True)
def polo_(x,y,z,mode):
    ax=abs(x);o=.013;d=rumpf(ax,y,z,o,.026);t,q,w=armlok(ax,y,z)
    r=lerp(t,UT,UR)+.008+.017*ss(.05,.19,t);e=max((sqrt(q*q+(w-.004)**2)-r)*.95,max(-.03-t,t-.30));e=smin(e,ell(ax-.188,y-1.394,z,.070,.078,.071),.035)
    d=smin(d,e,.055);d=smin(d,hals(x,y,z)-.006,.02)-hemdfalten(x,y,z,ss(.30,.17,ax+ (0. if t<0 else 0.)))-armfalten(x,y,z,ss(-.02,.06,t),0.)
    return d
@njit(cache=True,fastmath=True)
def polo(x,y,z):
    ax=abs(x);d=polo_(x,y,z,0);t,q,w=armlok(ax,y,z)
    s=.0018*(ss(.166,.169,t)*ss(.0,.05,ax-.16));h=.0014*ss(.915,.912,y-.004*sin(x*9))
    d-=s+h
    d=smax(d,(t-.187) if ax>.17 else -1.,.004);d=smax(d,.888-.010*cos(x*8)-y,.004)
    d=max(d,y-1.492+z*.16);v=max(ax-(y-1.418)*.40,1.420-y)
    if z>0: d=max(d,-v)
    if z>0 and 1.30<y<1.46: d=smin(d,max(polo_(x,y,z,0)-.0028,ax-.016),.002)
    return d
@njit(cache=True,fastmath=True)
def kragen(x,y,z):
    b=smin(polo_(x,y,z,0),hals(x,y,z)-.013,.018);ph=abs(atan2(x,z+.012))
    top=1.538-.030*ss(1.9,.2,ph)-z*.05;bot=1.440+.040*min(1.,max(0.,(ph-.22)/.95))-z*.06+.010*ss(1.5,3.,ph)
    d=abs(b-.0055)-.0032;gap=.05+max(0.,1.512-y)*.95*0.+(1.515-y)*2.3*ss(1.52,1.44,y)
    d=smax(d,y-top,.004);d=smax(d,bot-y,.004);return smax(d,(max(.05,gap*.55)-ph)*.07,.004)
@njit(cache=True,fastmath=True)
def knoepfe(x,y,z):
    d=1.
    for by in (1.415,1.375,1.335):
        # auf der Leiste
        zz=0.;lo=.05;hi=.22
        for _ in range(12):
            m=(lo+hi)/2
            if polo_(0.,by,m,0)<.0028: lo=m
            else: hi=m
        d=min(d,ell(x,y-by,z-lo-.0005,.0058,.0058,.0026))
    return d
@njit(cache=True,fastmath=True)
def weste(x,y,z):
    ax=abs(x);b=rumpf(ax,y,z,.030,.028)-hemdfalten(x,y,z,.45);d=b;t,q,w=armlok(ax,y,z)
    d=max(d,.905-y);d=smax(d,ax-(.150+.02*ss(1.25,1.0,y)),.006) if y>1.2 else d
    d=max(d,-(ell(ax-.225,y-1.33,z,.085,.13,.14)));d=max(d,y-1.485);v=max(ax-(y-1.17)*.27,1.17-y)
    if z>-.02: d=max(d,-v)
    return max(d,-(rumpf(ax,y,z,.019,.027)-hemdfalten(x,y,z,.45)))
@njit(cache=True,fastmath=True)
def hose_(x,y,z,w0,w1,lang):
    ax=abs(x);t,q,w=beinlok(ax,y,z);d=torso(ax,y,z,.005+.004*ss(.98,.88,y),0.);d=smin(d,ell(ax-.075,y-.895,z+.062,.093,.088,.077),.05)
    r=lerp(t,LT,LR_);r=max(r+w0,(.074+w1) if lang>0 else .094+.012*ss(.1,.4,t))
    c=lerp(t,LT,LZ)*.6;d=smin(d,max((sqrt(q*q+(w-c)**2)-r)*.95,max(-.04-t,t-.9)),.035)
    return d-hosenfalten(x,y,z,1.,lang)
@njit(cache=True,fastmath=True)
def hose(x,y,z):
    ax=abs(x);t,q,w=beinlok(ax,y,z);d=hose_(x,y,z,.012,-.006,1.);d=smax(d,y-.985,.004);d=smax(d,t-.842-.012*(w>0)*0.+.02*ss(-.02,.06,w),.004)
    # Taschennaht, Schritt
    return d
@njit(cache=True,fastmath=True)
def shorts(x,y,z):
    t,q,w=beinlok(abs(x),y,z);d=hose_(x,y,z,.016,0.,0.);return smax(smax(d,y-.985,.004),t-.385,.004)
@njit(cache=True,fastmath=True)
def eng(x,y,z,o,f):
    d=koerper(x,y,z,o);ax=abs(x);t,q,w=armlok(ax,y,z);tt,qq,ww=beinlok(ax,y,z)
    k=.0030*exp(-((t-.29)/.05)**2)*(kamm(t*38,atan2(w,q)*1.5,3.,1.4)-.3)*(ax>.25)+.0032*exp(-((tt-.46)/.05)**2)*(kamm(tt*34,atan2(ww,qq)*1.4,3.,1.4)-.3)*(y<.7)
    k+=.0032*ss(1.0,1.06,y)*ss(1.2,1.1,y)*(kamm(y*26+ax*5,atan2(x,z)*1.8,3.,1.4)-.3);return d-k*f
@njit(cache=True,fastmath=True)
def neo(x,y,z):
    ax=abs(x);t,q,w=armlok(ax,y,z);tt,qq,ww=beinlok(ax,y,z);d=eng(x,y,z,.0055,1.2);d=smax(d,(t-.52) if ax>.3 else -1.,.004);d=smax(d,(tt-.80) if y<.5 else -1.,.004);return smax(d,y-1.525+z*.1,.004)
@njit(cache=True,fastmath=True)
def trikot(x,y,z):
    ax=abs(x);t,q,w=armlok(ax,y,z);d=eng(x,y,z,.0065,1.7);h=max(ax-.115,abs(y-1.0)-.062)
    if z<0: d=smin(d,max(d-.011-.004*ss(.95,1.06,y),h),.012);
    d=smax(d,(t-.205) if ax>.2 else -1.,.004);d=smax(d,.915-.02*(z<0)-y,.004);return smax(d,y-1.518+z*.12,.004)
@njit(cache=True,fastmath=True)
def radhose(x,y,z):
    ax=abs(x);tt,qq,ww=beinlok(ax,y,z);d=eng(x,y,z,.0045,.8);d=smax(d,(tt-.335) if y<.8 else -1.,.003);return smax(d,y-1.0,.004)
@njit(cache=True,fastmath=True)
def jacke(x,y,z):
    ax=abs(x);t,q,w=armlok(ax,y,z);d=rumpf(ax,y,z,.030,.012);r=lerp(t,UT,UR)+.021;r=max(r,.050)
    e=max((sqrt(q*q+w*w)-r)*.95,max(-.03-t,t-.6));e=smin(e,ell(ax-.190,y-1.394,z,.082,.090,.084),.03);d=smin(d,e,.06);d=smin(d,hals(x,y,z)-.026,.03)
    if ax<.24 and y<1.36: d-=.0060*(abs(sin((y-.02*cos(x*12))*48))**.6-.5)
    d-=hemdfalten(x,y,z,.35)+armfalten(x,y,z,1.15*ss(-.02,.06,t),1.2)
    d=smax(d,(t-.535) if ax>.3 else -1.,.005);d=smax(d,.86-y,.006);return smax(d,y-1.548+z*.15,.006)
@njit(cache=True,fastmath=True)
def skihose(x,y,z):
    t,q,w=beinlok(abs(x),y,z);return smax(smax(hose_(x,y,z,.022,.014,1.),y-.985,.004),t-.83,.004)
@njit(cache=True,fastmath=True)
def hand(x,y,z):
    ax=abs(x);t,q,w=armlok(ax,y,z);u=t-.545   # u entlang, q nach aussen, w nach vorn
    d=smax(sqrt(q*q*1.15+w*w*.80)-.0275,t-.57,.01);d=max(d,.45-t)
    if t<.545: d=min(d,arm(ax,y,z,0.))
    d=smin(d,rbox(u-.046,q+.002,w-.002,.047,.0145,.041,.013),.022)
    d=smin(d,ell(u-.030,q+.010,w-.026,.034,.015,.018),.02)
    L=(.040,.045,.042,.033);
    for i in range(4):
        z0=.030-i*.0195;c=.30+i*.07;a=.0
        px=.088-.004*abs(i-1.2);pq=-.002;l=L[i];r=.0092-.0006*(i==3)
        x1=px+l*cos(c);q1=pq-l*sin(c);x2=x1+l*.62*cos(c+.45);q2=q1-l*.62*sin(c+.45);x3=x2+l*.48*cos(c+.8);q3=q2-l*.48*sin(c+.8);zz=z0*1.04
        f=smin(cap(u,q,w,px-.01,pq,z0*.94,x1,q1,zz,r+.0008,r),cap(u,q,w,x1,q1,zz,x2,q2,zz,r*.98,r*.92),.003);f=smin(f,cap(u,q,w,x2,q2,zz,x3,q3,zz,r*.92,r*.80),.003);d=smin(d,f,.008)
    f=smin(cap(u,q,w,.014,-.008,.030,.050,-.018,.058,.0145,.0112),cap(u,q,w,.050,-.018,.058,.084,-.024,.063,.0108,.0088),.004);return smin(d,f,.012)
@njit(cache=True,fastmath=True)
def arme(x,y,z):
    t,q,w=armlok(abs(x),y,z);return max(arm(abs(x),y,z,0.),max(.10-t,t-.52))
@njit(cache=True,fastmath=True)
def unterschenkel(x,y,z):
    t,q,w=beinlok(abs(x),y,z);ax=abs(x);return max(smin(bein(ax,y,z,0.),cap(t,q,w,.40,0,.030,.45,0,.034,.026,.022),.03),max(.27-t,t-.86))
# Fuss lokal: Ursprung Knoechel
@njit(cache=True)
def fuss(x,y,z):
    t,q,w=beinlok(abs(x),y,z);return q,-(t-.85),w
@njit(cache=True,fastmath=True)
def barfuss(x,y,z):
    a,b,w=fuss(x,y,z);d=cap(a,b,w,0,.06,-.004,0,-.01,-.006,.036,.034);d=smin(d,cap(a,b,w,0,-.046,-.040,.0,-.052,.110,.032,.024),.04);d=smin(d,ell(a,b+.050,w-.085,.044,.022,.075),.03);d=smin(d,cap(a,b,w,0,.0,.0,0,-.045,.085,.034,.022),.03)
    for i in range(5):
        xx=-.032+i*.0155;l=(.178,.172,.165,.156,.145)[i];d=smin(d,cap(a,b,w,xx*.9,-.060,.12,xx,-.066,l,.010,.0095-.0005*i+.004*(i==0)),.006)
    return max(d,-.0795-b)
@njit(cache=True,fastmath=True)
def schuh(x,y,z,o,hi):
    a,b,w=fuss(x,y,z);hw=.036+.012*ss(.0,.11,w)-.014*ss(.13,.20,w);sx=a+.006*ss(.05,.18,w)
    d=smin(ell(sx,b+.040,w-.105,hw+o+.004,.040+o,.098),ell(sx,b+.038,w+.020,.040+o,.050+o,.062),.05);d=smin(d,cap(a,b,w,0,.018+hi,-.012,0,-.03,.03,.042+o,.042+o),.04)
    d=max(d,-.066-b);return smax(d,b-.030-hi-.02*ss(.02,-.06,w),.006)
@njit(cache=True,fastmath=True)
def sneaker(x,y,z):
    a,b,w=fuss(x,y,z);d=schuh(x,y,z,.004,0.)
    if .02<w<.105 and abs(a)<.026 and b>-.045: d-=.0032*max(0.,sin(w*230))
    return smax(d,-cap(a,b,w,0,.0,-.008,0,.1,-.012,.036,.040),.006)
@njit(cache=True,fastmath=True)
def sohle(x,y,z):
    a,b,w=fuss(x,y,z);sx=a+.006*ss(.05,.18,w);hw=.040+.013*ss(.0,.11,w);L=.143;zz=w-.062
    e=((abs(sx)/hw)**2.6+(abs(zz)/L)**3.4)**(1/2.8);d=(e-1)*.045;return smax(d,abs(b+.066)-.0135,.005)
@njit(cache=True,fastmath=True)
def skischuh(x,y,z):
    a,b,w=fuss(x,y,z);d=smin(rbox(a,b+.030,w-.045,.050,.046,.150,.030),cap(a,b,w,0,-.02,-.018,0,.19,.030,.058,.066),.03)
    for h in (-.02,.05,.11,.16): d-=.003*exp(-((b-h)/.010)**2)
    return max(d,b-.20)
@njit(cache=True,fastmath=True)
def socken(x,y,z):
    t,q,w=beinlok(abs(x),y,z);d=bein(abs(x),y,z,.003);a,b,c=fuss(x,y,z);d=smin(d,cap(a,b,c,0,.02,-.006,0,-.03,.02,.037,.036),.02);return smax(max(d,-.05-b),.715-t,.003)
@njit(cache=True,fastmath=True)
def handschuh(x,y,z):
    t,q,w=armlok(abs(x),y,z);d=hand(x,y,z)-.0055;return smax(smin(d,max(sqrt(q*q+w*w)-.044,abs(t-.535)-.022),.01),.505-t,.004)
@njit(cache=True,fastmath=True)
def radhandschuh(x,y,z):
    t,q,w=armlok(abs(x),y,z);return smax(hand(x,y,z)-.0022,.535-t,.003)
# ---- Kopf: lokal um (0,1.55,0)
@njit(cache=True,fastmath=True)
def schaedel(x,y,z,o):
    d=ell(x,y-.150,z+.010,.077+o,.088+o,.098+o);return smin(d,ell(x,y-.115,z-.012,.069+o,.085+o,.078+o),.03)
@njit(cache=True,fastmath=True)
def kopf(x,yw,z):
    y=yw-1.55;ax=abs(x);d=schaedel(x,y,z,0.)
    d=smin(d,ell(x,y-.052,z-.030,.056,.052,.062),.035)                 # Kiefer
    d=smin(d,cap(ax,y,z,.050,.070,-.004,.018,.022,.074,.017,.016),.03)  # Kieferkante
    d=smin(d,ell(x,y-.022,z-.076,.020,.016,.018),.02)                 # Kinn
    d=smin(d,ell(ax-.044,y-.096,z-.058,.024,.020,.024),.035);d=smin(d,ell(ax-.040,y-.068,z-.038,.022,.034,.030),.022)
    d=smin(d,cap(ax,y,z,.012,.1385,.090,.052,.139,.066,.0095,.010),.016)     # Brauenwulst
    d=smax(d,-ell(ax-.032,y-.119,z-.101,.020,.0115,.015),.018)         # Augenhoehle
    d=smin(d,cap(x,y,z,0,.128,.088,0,.090,.1085,.0065,.0092),.012)     # Nasenruecken
    d=smin(d,ell(x,y-.086,z-.1075,.0105,.0095,.0110),.007);d=smin(d,ell(ax-.0115,y-.0825,z-.0965,.0078,.0072,.0105),.006)
    d=smax(d,-ell(ax-.0062,y-.0765,z-.1045,.0036,.0030,.0050),.003)
    d=smin(d,ell(x,y-.057,z-.074,.034,.022,.022),.022)                 # Mundpartie
    d=smin(d,ell(ax-.0085,y-.0618-ax*.07,z-.0950+ax*.10,.0200,.0042,.0068),.005);d=smin(d,ell(x,y-.0518-ax*ax*4.5,z-.0945+ax*ax*2.5,.0225,.0054,.0072),.005)
    d=smax(d,-cap(ax,y,z,0,.0567,.1030,.0270,.0607,.0935,.0014,.0010),.003)
    d=smin(d,ell(ax-.0322,y-.1185,z-.0790,.0162,.0128,.0140),.003);d=smax(d,-ell(ax-.0322,y-.1185,z-.0960,.0118,.0046,.0110),.002) # Lider
    # Ohr
    ex=ax-.0795;ey=y-.112;ez=z+.006;ra=ez*.94+ey*.2
    o_=ell(ex-.004-ez*-.25,ey,ra,.0085,.0315,.0195);o_=smax(o_,-ell(ex-.0115,ey-.002,ra-.002,.0065,.0215,.0115),.004);d=smin(d,o_,.008)
    d=smin(d,cap(x,yw,z,0,1.40,-.020,0,1.60,-.004,.062,.053),.030)     # Hals
    d=smin(d,cap(ax,yw,z,.020,1.46,.030,.052,1.625,-.030,.010,.011),.02) # Kopfwender
    d=smin(d,ell(x,yw-1.532,z-.052,.010,.013,.008),.012)
    return max(d,1.425-yw)
SX=.040  # Scheitel links (x>0 = links von Kevin)
@njit(cache=True,fastmath=True)
def haar(x,yw,z):
    y=yw-1.55;b=schaedel(x,y,z,0.);ax=abs(x)
    # Haaransatz
    front=.192-.10*0-2.2*max(0.,ax-.045)**1.0*.55;hl=front if z>0 else 0.
    seite=.108+.0*ax
    # Stirnlinie: oberhalb y0(x)
    y0=.186-.018*ss(.03,.075,ax)
    if z>.030: gr=(y0-y)
    elif z>-.012: gr=mixf(.092,y0,ss(.012,.030,z))-y   # Koteletten
    else: gr=mixf(.030,.075,ss(-.075,-.02,z))-y
    top=ss(.150,.205,y)
    s=x-SX-.012*ss(.05,-.06,z)
    # rechts vom Scheitel volumig hinuebergekaemmt, links kurz angelegt
    vol=.0075+.0215*top*ss(.0,-.030,s)*(1-.55*ss(-.03,-.115,s))+.0050*ss(-.0,.02,s)*top
    vol+=.0060*ss(.05,.09,z)*top*ss(.0,-.03,s)          # Tolle vorn
    vol*=1-.62*ss(.135,.095,y)
    ru=exp(-(s/.0042)**2)*top*ss(-.075,-.04,z);vol-=.0080*ru
    # Straehnen quer (oben) bzw. nach hinten unten (Seite)
    st=(z*1.0+.25*x+.10*y) if s<0 else (z+.35*y)
    n=noi(st*330,s*10+3,y*10)*.50+noi(st*700,s*14,y*14+5)*.35+noi(st*120,s*7,y*7+2)*.40
    vol+=(n-.62)*(.0056*top+.0022);d=b-vol
    d=smax(d,gr+(noi(x*300,z*220,2.)-.5)*.006,.006)
    # Ohren frei
    d=smax(d,-ell(ax-.088,y-.110,z+.006,.022,.034,.024),.004);return max(d,-(b+.004))
@njit(cache=True)
def mixf(a,b,t): return a+(b-a)*t
@njit(cache=True,fastmath=True)
def haarlang(x,yw,z):
    y=yw-1.55;d=min(haar(x,yw,z),1.);b=ell(x,y-.02,z+.050,.080,.165,.055);n=noi(x*170,y*7,z*170);b=smax(b-.006*n,(z-.012),.02);return smax(smin(d,b,.03),-(kopf(x,yw,z)+.002),.004)
@njit(cache=True,fastmath=True)
def bart(x,yw,z):
    y=yw-1.55;ax=abs(x);d=kopf(x,yw,z);k=.0055+.011*ss(.05,.01,y)*ss(.0,.05,z)+.003*noi(x*230,y*60,z*230)
    g=max(y-(.072+.045*ss(.045,.075,ax)),-(y+.012));g=max(g,-.010-z);m=ell(x,y-.0565,z-.1,.026,.0085,.03);return max(max(d-k,g),max(-m,-(d+.003)))
@njit(cache=True,fastmath=True)
def brauen(x,yw,z):
    y=yw-1.55;ax=abs(x);d=kopf(x,yw,z)-.0016-.0016*noi(ax*500+y*300,y*60,3.);c=.1425+.0055*ss(.012,.036,ax)-.008*ss(.038,.056,ax);return max(d,max(abs(y-c)-.0036*(1.05-ss(.03,.06,ax)*.6),abs(ax-.034)-.0205))
@njit(cache=True,fastmath=True)
def augen(x,yw,z): return ell(abs(x)-.0322,yw-1.6685,z-.0800,.0116,.0116,.0116)
@njit(cache=True,fastmath=True)
def iris(x,yw,z): return ell(abs(x)-.0318,yw-1.6685,z-.0900,.0054,.0054,.0022)
# Sonnenbrille: Wayfarer-Schnitt, gebogene Front
@njit(cache=True)
def linse2(ax,y):
    xx=ax-.0335;h=.0205+.03*xx*.5;t=xx/.0262;u=(y+.0015-.035*xx*3);n=3.2;w=.0262-.10*max(0.,-u);return ((abs(xx)/w)**n+(abs(u)/.0205)**n)**(1/n)-1
@njit(cache=True)
def bogen(ax): return .1165-ax*ax*4.6-7.0e2*max(0.,ax-.045)**3
@njit(cache=True,fastmath=True)
def rahmen(x,yw,z):
    y=yw-1.667;ax=abs(x);f=linse2(ax,y)*.0215;s=z-bogen(ax)-y*.10
    d=max(max(f-.0050,-(f+.0002)),abs(s)-.0021);br=max(max(abs(y-.0085)-.0042,ax-.012),abs(s)-.0024);d=min(d,br);ec=max(max(abs(y-.0125)-.0065,abs(ax-.0645)-.0055),abs(s)-.003);d=smin(d,ec,.002)
    b=max(rbox(ax-.0735-.05*max(0.,-z)*.35,y-.0125+max(0.,-z+.0)*.10,z-.030,.0017,.0050-.012*max(0.,.05-z)*.3,.066,.0012),-1.);b=min(b,cap(ax,y,z,.0765,.009,-.030,.0765,-.018,-.052,.0026,.0022));return min(d,b)
@njit(cache=True,fastmath=True)
def glas(x,yw,z):
    y=yw-1.667;ax=abs(x);return max(linse2(ax,y)*.0215,abs(z-bogen(ax)-y*.10-.0004)-.0010)
@njit(cache=True,fastmath=True)
def sport(x,yw,z):
    y=yw-1.667;ax=abs(x);s=z-(.1200-ax*ax*6.4-2.0e2*max(0.,ax-.05)**3)-y*.12;h=.0235-.06*max(0.,ax-.02)*3.2*.5;lo=-h*.95+.013*exp(-(ax/.011)**2);f=max(max(y-h*.75,lo-y),ax-.072);return smax(f,abs(s)-.0011,.0015)
@njit(cache=True,fastmath=True)
def sportrahmen(x,yw,z):
    y=yw-1.667;ax=abs(x);s=z-(.1200-ax*ax*6.4-2.0e2*max(0.,ax-.05)**3)-y*.12;h=.0235-.06*max(0.,ax-.02)*3.2*.5;d=max(max(abs(y-h*.75)-.0028,abs(s)-.0026),ax-.0735);return min(d,rbox(ax-.0755,y-.012+max(0.,-z)*.08,z-.022,.0018,.0036,.066,.0012))
# ---- Helme und Skibrille (Kopf lokal um 1.55)
@njit(cache=True,fastmath=True)
def hrand(z): return .140+.034*ss(.02,.10,z)-.034*(1-ss(-.105,-.02,z))
@njit(cache=True,fastmath=True)
def schlitz(x,y,z,z0,l,dr):
    a=atan2(x,y-.128);k=1-.22*(1-ss(-.10,.02,z));d=1.
    for i in range(3):
        c=(0.,.43,.86)[i]*k;L=l*(1.,.96,.78)[i];u=(z-z0-(0.,-.004,-.012)[i])/L;w=.0112*sqrt(max(0.,1-u*u))*(1.,1.,.9)[i]
        d=min(d,max(abs(abs(a)-c)*.108-w,abs(u)*L-L))
    return d
@njit(cache=True,fastmath=True)
def helm(x,yw,z):
    y=yw-1.55;d=smin(ell(x,y-.150,z+.014,.0985,.1070,.1240),ell(x,y-.146,z+.060,.0800,.0860,.1020),.05)
    d=smax(d,hrand(z)-y,.010);d=smax(d,-min(schlitz(x,y,z,.052,.050,0),schlitz(x,y,z,-.066,.050,0)),.009)
    return smax(d,-schaedel(x,y,z,.0105),.003)
@njit(cache=True,fastmath=True)
def helminnen(x,yw,z):
    y=yw-1.55;return smax(abs(schaedel(x,y,z,.0078))-.0022,hrand(z)+.004-y,.002)
@njit(cache=True,fastmath=True)
def haarhelm(x,yw,z): return max(haar(x,yw,z),schaedel(x,yw-1.55,z,.0045))
@njit(cache=True)
def seg2(a,b,a0,b0,a1,b1):
    da=a1-a0;db=b1-b0;t=min(1.,max(0.,((a-a0)*da+(b-b0)*db)/(da*da+db*db)));return sqrt((a-a0-da*t)**2+(b-b0-db*t)**2)
@njit(cache=True,fastmath=True)
def riemen(x,yw,z):
    y=yw-1.55;ax=abs(x);k=schaedel(x,y,z,0.);h=abs(kopf(x,yw,z)-.0022)-.0012
    s=min(seg2(y,z,.160,.044,.056,.006),seg2(y,z,.150,-.052,.056,.006))-.0050
    if ax<.040 or y<.050: s=1.
    c=abs(((y-.056)*.050+(z-.006)*.066)/.0828)-.0050
    if y>.060 or z<-.0: c=1.
    return max(h,min(s,c))
@njit(cache=True,fastmath=True)
def skiaus(x,y,z): return ell(x,y-.146,z+.012,.1060,.1130,.1240)
@njit(cache=True,fastmath=True)
def skihelm(x,yw,z):
    y=yw-1.55;d=skiaus(x,y,z);r=.058+.110*ss(.028,.066,z);d=smax(d,r-y,.012)
    a=atan2(x,y-.128)
    for zz in (.045,-.045):
        u=(z-zz)/.030;d=smax(d,-max(abs(abs(a)-.40)*.11-.0075*sqrt(max(0.,1-u*u)),abs(z-zz)-.030),.006)
    d-=.0030*exp(-((y-(r+.012))/.0045)**2)
    return smax(d,-schaedel(x,y,z,.0100),.003)
@njit(cache=True)
def gog2(ax,y): return ((ax/.0800)**3.2+(abs(y-.117+.10*max(0.,ax-.03)*0.)/.0385)**3.2)**(1/3.2)-1
@njit(cache=True,fastmath=True)
def gogr(x,y,z): return sqrt(x*x*1.12+(z+.030)**2)-.1500+(y-.117)**2*3.
@njit(cache=True,fastmath=True)
def gognase(x,y,z): return ell(x,y-.074,z-.10,.0195,.024,.06)
@njit(cache=True,fastmath=True)
def gglas(x,yw,z):
    y=yw-1.55;ax=abs(x);f=gog2(ax,y)*.038;return smax(smax(max(f+.0045,.0-z),abs(gogr(x,y,z))-.0018,.002),-gognase(x,y,z)+.004,.004)
@njit(cache=True,fastmath=True)
def grahmen(x,yw,z):
    y=yw-1.55;ax=abs(x);f=gog2(ax,y)*.038;r=gogr(x,y,z);d=smax(smax(f-.0020,abs(r+.013)-.0145,.004),-smax(f+.0052,-(r+.004),.002),.002)
    return max(smax(smax(d,-gognase(x,y,z),.004),-(kopf(x,yw,z)+.002),.002),.0-z)
@njit(cache=True,fastmath=True)
def gband(x,yw,z):
    y=yw-1.55;return max(max(abs(skiaus(x,y,z)-.0012)-.0020,abs(y-.120)-.0150),z-.052)
P={ # name:(fn, box, h, tris hi, tris mid, tris lo)
 'kopf':(kopf,((-.1,1.42,-.125),(.1,1.81,.125)),.0021,9000,2600,420),'haar':(haar,((-.11,1.57,-.135),(.11,1.83,.13)),.0019,9000,2200,260),'haarlang':(haarlang,((-.11,1.38,-.14),(.11,1.83,.13)),.003,3000,1500,300),
 'bart':(bart,((-.1,1.53,-.03),(.1,1.68,.14)),.002,2600,1100,60),'brauen':(brauen,((-.065,1.68,.05),(.065,1.71,.12)),.001,900,240,0),'augen':(augen,((-.05,1.65,.06),(.05,1.69,.1)),.0012,700,200,24),'iris':(iris,((-.045,1.655,.084),(.045,1.682,.095)),.0006,400,120,0),
 'rahmen':(rahmen,((-.085,1.635,-.06),(.085,1.695,.13)),.0008,3600,900,60),'glas':(glas,((-.07,1.64,.08),(.07,1.695,.13)),.0008,700,260,24),'sport':(sport,((-.08,1.64,.03),(.08,1.70,.135)),.0009,900,300,30),'sportrahmen':(sportrahmen,((-.085,1.65,-.05),(.085,1.70,.135)),.0009,1400,400,0),
 'helm':(helm,((-.112,1.64,-.175),(.112,1.82,.125)),.0017,12000,3200,300),'helminnen':(helminnen,((-.10,1.64,-.125),(.10,1.81,.11)),.0026,1600,600,0),'haarhelm':(haarhelm,((-.10,1.57,-.13),(.10,1.81,.12)),.0022,3200,1000,120),'riemen':(riemen,((-.095,1.53,-.07),(.095,1.72,.08)),.0009,2600,700,0),
 'skihelm':(skihelm,((-.12,1.59,-.15),(.12,1.83,.125)),.0021,8000,2600,260),'gglas':(gglas,((-.09,1.61,.0),(.09,1.72,.13)),.0013,900,320,30),'grahmen':(grahmen,((-.095,1.61,-.004),(.095,1.72,.135)),.0014,2600,800,0),'gband':(gband,((-.12,1.63,-.15),(.12,1.71,.06)),.0012,1600,500,0),
 'arme':(arme,((-.62,.98,-.09),(.62,1.42,.09)),.004,2600,1000,120),'hand':(hand,((-.80,.80,-.08),(.80,1.12,.09)),.0024,8000,2400,180),
 'waden':(unterschenkel,((-.28,.03,-.11),(.28,.70,.11)),.004,2600,1000,120),'fuss':(barfuss,((-.27,-.02,-.10),(.27,.17,.21)),.003,3200,1200,0),
 'polo':(polo,((-.40,.86,-.19),(.40,1.53,.21)),.0035,15000,5200,760),'kragen':(kragen,((-.16,1.40,-.13),(.16,1.56,.14)),.0016,4200,1300,110),'knoepfe':(knoepfe,((-.01,1.32,.09),(.01,1.43,.17)),.0011,420,120,0),
 'weste':(weste,((-.24,.88,-.21),(.24,1.51,.23)),.0035,7000,2600,0),'hose':(hose,((-.30,.05,-.20),(.30,1.0,.20)),.004,13000,4600,700),'shorts':(shorts,((-.28,.50,-.20),(.28,1.0,.20)),.0038,7000,2600,0),
 'neo':(neo,((-.62,.12,-.17),(.62,1.54,.17)),.0042,15000,5200,0),'trikot':(trikot,((-.42,.88,-.18),(.42,1.55,.17)),.0035,11000,3800,0),'radhose':(radhose,((-.26,.57,-.17),(.26,1.02,.14)),.0038,6000,2200,0),
 'jacke':(jacke,((-.66,.83,-.20),(.66,1.58,.22)),.0044,17000,5600,0),'skihose':(skihose,((-.32,.06,-.21),(.32,1.0,.21)),.0044,10000,3800,0),
 'sneaker':(sneaker,((-.27,-.02,-.10),(.27,.15,.23)),.0026,5200,1700,120),'sohle':(sohle,((-.27,-.03,-.11),(.27,.05,.24)),.0028,1600,600,60),'skischuh':(skischuh,((-.28,-.02,-.14),(.28,.30,.22)),.0035,4200,1600,0),'socken':(socken,((-.24,.01,-.07),(.24,.26,.07)),.003,1800,700,0),
 'handschuh':(handschuh,((-.80,.80,-.08),(.80,1.08,.09)),.003,5000,1800,0),'radhandschuh':(radhandschuh,((-.80,.80,-.08),(.80,1.05,.09)),.0026,7000,2200,0)}
def feld(fn,box,h):
    lo=np.array(box[0]);n=np.ceil((np.array(box[1])-lo)/h).astype(int)+1
    return _feld(fn,lo[0],lo[1],lo[2],n[0],n[1],n[2],h),lo
_c={}
def _feld(fn,x0,y0,z0,nx,ny,nz,h):
    if fn not in _c:
        @njit(parallel=True,fastmath=True)
        def f(x0,y0,z0,nx,ny,nz,h):
            o=np.empty((nx,ny,nz),np.float32)
            for i in prange(nx):
                for j in range(ny):
                    for k in range(nz): o[i,j,k]=fn(x0+i*h,y0+j*h,z0+k*h)
            return o
        @njit(parallel=True)
        def g(P,e):
            o=np.empty(P.shape,np.float64)
            for i in prange(len(P)):
                x,y,z=P[i];o[i,0]=fn(x+e,y,z)-fn(x-e,y,z);o[i,1]=fn(x,y+e,z)-fn(x,y-e,z);o[i,2]=fn(x,y,z+e)-fn(x,y,z-e)
            return o
        _c[fn]=(f,g)
    return _c[fn][0](x0,y0,z0,nx,ny,nz,h)
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def gewichte(V,name):
    """Knochen: 0 Rumpf 1 Kopf 2,3,4 Arm+x 5,6,7 Arm-x 8,9,10 Bein+x 11,12,13 Bein-x"""
    n=len(V);W=np.zeros((n,14));x,y,z=V.T;ax=abs(x);xs=ax-.198;yy=y-1.395;t=xs*SA-yy*CA;lx=ax-.092;ly=y-.93;tt=lx*SL-ly*CL
    if name in('kopf','haar','haarlang','bart','brauen','augen','iris','rahmen','glas','sport','sportrahmen','helm','helminnen','haarhelm','riemen','skihelm','gglas','grahmen','gband'):
        k=sm(1.50,1.585,y-.25*np.minimum(z,0)) if name in('kopf','haarlang') else np.ones(n)
        if name=='haarlang': k=np.maximum(k,.8)
        W[:,1]=k;W[:,0]=1-k;return W
    # Arm: Grenze entlang der Achselhoehle
    q=xs*CA+yy*SA; a=sm(-.055,.075,t+.25*np.maximum(0,q)*0)*sm(.135,.205,ax+np.maximum(0,(y-1.36))*.0)
    a=np.where(t>.13,1.,a)*(y>.7)*(ax>.13)*sm(-.165,-.085,q); 
    if name in('hand','handschuh','radhandschuh','arme'): a=np.ones(n)
    if name in('hose','shorts','waden','fuss','sneaker','sohle','skischuh','socken','skihose','radhose'): a=np.zeros(n)
    e=sm(.28-.045,.28+.045,t);h=sm(.545-.022,.545+.022,t)
    if name in('knoepfe','kragen','weste'): a=a*0
    b=sm(-.050,.085,tt)*(y<1.02)
    if name in('waden','fuss','sneaker','sohle','skischuh','socken'): b=np.ones(n)
    b=np.where(a>0.5,0,b)
    if name=='polo' or name=='jacke' or name=='trikot' or name=='weste': b=b*.8
    kn=sm(.43-.06,.43+.06,tt);f=sm(.85-.035,.85+.03,tt)
    if name in('fuss','sneaker','sohle'): f=np.maximum(f,.0+1.*(tt>.80)) if name=='sohle' else sm(.79,.84,tt)
    if name=='skischuh': f=np.ones(n)
    sp=sm(-.028,.028,x)
    for s,A,B in((1,2,8),(-1,5,11)):
        m=(x*s>0);sb=sp if s>0 else 1-sp
        W[:,A]+=a*(1-e)*m;W[:,A+1]+=a*e*(1-h)*m;W[:,A+2]+=a*e*h*m
        W[:,B]+=b*(1-kn)*sb;W[:,B+1]+=b*kn*(1-f)*sb;W[:,B+2]+=b*kn*f*sb
    W[:,0]=np.maximum(0,1-W.sum(1));return W/W.sum(1,keepdims=True)
def toenung(V,N,name):
    """RGB-Faktor 0..255 (200 = 1)"""
    x,y,z=V.T;ax=abs(x);c=np.ones((len(V),3));yl=y-1.55
    if name=='kopf':
        lip=np.exp(-((ax/.0235)**4))*np.exp(-(((yl-.0568-ax*ax*5)/.0072)**4))*(z>.080);c*=1-lip[:,None]*np.array([.10,.27,.24])
        st=sm(.086,.066,yl+.10*np.maximum(0,.055-ax)*0-.35*np.maximum(0,ax-.05))*sm(-.012,.012,z)*sm(1.52,1.555,y)*(1-lip);r=rng.random(len(V));c*=1-(st*(.10+.07*r))[:,None]*np.array([1.15,1.,.8])
        ck=np.exp(-((ax-.046)/.02)**2-((yl-.095)/.018)**2)*(z>.03)+.7*np.exp(-(ax/.012)**2-((yl-.087)/.012)**2)*(z>.09);c*=1-ck[:,None]*np.array([-.03,.13,.13])
        ey=np.exp(-((ax-.032)/.017)**2-((yl-.119)/.011)**2)*(z>.06);c*=1-ey[:,None]*np.array([.16,.22,.20]);er=(ax>.076)*(abs(yl-.11)<.035);c*=1-er[:,None]*np.array([.0,.12,.12])
    if name in('hand','arme'): 
        t=(ax-.198)*SA-(y-1.395)*CA;tip=sm(.68,.72,t);c*=1-tip[:,None]*np.array([.0,.10,.10])
    return c
def bau(name,lvl):
    fn,box,h,*T_=P[name];F,lo=CF[name];v,f,_,_=marching_cubes(F,0.);v=v*h+lo;nt=T_[lvl]
    if nt==0: return None
    if len(f)>nt: v,f=fs.simplify(v.astype(np.float32),f.astype(np.int32),target_count=nt,agg=4)
    v=np.asarray(v,np.float64);f=np.asarray(f,np.int64)
    g=_c[fn][1](v,max(h*.55,.0009) if lvl==0 else h*1.2);n=g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-12)
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];fnm=np.cross(b-a,c-a);s=(fnm*n[f].sum(1)).sum(1)
    if np.median(np.sign(s))<0: f=f[:,::-1]
    # Umgebungsschatten: wie tief liegt die Stelle unter der geglaetteten Huelle
    occ=np.zeros(len(v))
    for r in(.012,.030):
        q=v+n*r;d=_wert(fn,q);occ+=np.clip(1-d/r,0,1)*.5
    col=toenung(v,n,name)*(1-(.20 if name in('kopf','hand','arme') else .40)*np.clip(occ,0,1))[:,None]
    return v,n,f,col,gewichte(v,name)
_w={}
def _wert(fn,Q):
    if fn not in _w:
        @njit(parallel=True)
        def g(P):
            o=np.empty(len(P))
            for i in prange(len(P)): o[i]=fn(P[i,0],P[i,1],P[i,2])
            return o
        _w[fn]=g
    return _w[fn](Q)
if __name__=='__main__':
    CF={};t0=time.time();buf=bytearray();K={}
    names=sys.argv[1].split(',') if len(sys.argv)>1 else list(P)
    for nm in names:
        fn,box,h,*_=P[nm];CF[nm]=feld(fn,box,h);K[nm]=[]
        for l in range(3):
            r=bau(nm,l)
            if r is None: K[nm].append(0);continue
            v,n,f,c,W=r;nv=len(v);assert nv<65536
            if l==0: np.savez(f'/tmp/m_{nm}.npz',v=v,n=n,f=f,c=c,W=W)
            ix=np.argsort(-W,1)[:,:4];w=np.take_along_axis(W,ix,1);w=np.round(w/w.sum(1,keepdims=True)*255).astype(int);w[:,0]+=255-w.sum(1)
            while len(buf)%4: buf.append(0)
            o=len(buf);buf+=np.round(np.clip(v,-3,3)*10000).astype('<i2').tobytes()
            while len(buf)%4: buf.append(0)
            buf+=np.round(n*127).astype(np.int8).tobytes()+np.clip(c*200,0,255).round().astype(np.uint8).tobytes()+ix.astype(np.uint8).tobytes()+w.astype(np.uint8).tobytes()
            while len(buf)%2: buf.append(0)
            buf+=f.astype('<u2').tobytes();K[nm].append([o,nv,len(f)])
        print(nm,K[nm],round(time.time()-t0,1),flush=True)
    while len(buf)%4: buf.append(0)
    if len(sys.argv)<2: json.dump({'b64':__import__('base64').b64encode(bytes(buf)).decode()},open('out/mesh/figur.json','w'));json.dump(K,open('mesh.json','w'),separators=(',',':'));print(len(buf)/1e6,'MB')
