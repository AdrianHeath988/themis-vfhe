#!/usr/bin/env python3
# ResNet-20 projection table. Counts are read from the compiled ResNet-20 proof plans (N=2^16); every cost is scaled
# from LeNet-5 (N=2^14, narrow primes) and from the measured bootstrap (N=2^13).
#
#   python3 reproductions/resnet20_projection.py <plan dir>
#
# The plan dir holds one sub-directory per configuration (silu_60bit, silu_33bit, sq_33bit, sq_33bit_k4) with the
# compiler's sidecar, crs_plan, maintenance_plan and region_plan JSON. reproductions/resnet20_plans.sh compiles
# them (about 300 MB) and then runs this script. BT and SPEEDUP are the bootstrap run's summary lines (serial,
# crs_load, proofs, CRS TB, keys; serial / prove wall); update them from bootstrap.sh's summary, or from
# bootstrap_breakdown.py, after a new bootstrap run.
import json,re,collections,os,sys
here=sys.argv[1] if len(sys.argv)>1 else 'results/resnet20_projection_20261106'; DAY=86400.; N=65536
SPEEDUP=94282/22600
Kn=1.135e6; Bcon=1795; BT=dict(serial=94282,load=15826,proofs=9686,tb=13.01,keys=1824); PT={'add','mulcp','addcp','mul','negate'}
def scale(wide,narrow,d,rot=1.41): return dict(p=(wide+narrow)/21*d/5*rot,t=(wide*5+narrow)/89*d/5*rot,c=(wide*2+narrow)/38*d/5*rot)
CFG=[("SiLU, 60-bit limbs, 12 levels","silu_60bit","ResNet.60",1.5,5,2.0,scale(30,0,7),1749),
     ("SiLU, 33-bit limbs, 22 levels","silu_33bit","ResNet.33",1.0,1.5,1.2,scale(18,22,9),1756),
     ("x^2,  33-bit limbs, 22 levels (model K)","sq_33bit","ResNet.33",1.0,1.5,1.2,scale(18,22,9),1756),
     ("x^2,  33-bit limbs, 22 levels (K pinned to 4)","sq_33bit_k4","ResNet.33",1.0,1.5,1.2,scale(18,22,9),1756)]
def load(d,s):
    E=json.load(open(f"{here}/{d}/{s}._hecate_ResNet.hevm.sidecar.json"))['entries']; p=json.load(open(f"{here}/{d}/{s}._hecate_ResNet.hevm.crs_plan.json"))['crs']
    m=json.load(open(f"{here}/{d}/{s}.maintenance_plan.json")); r=json.load(open(f"{here}/{d}/{s}.region_plan.json")); k=collections.Counter(e['op_kind'] for e in E)
    c=dict(k=k,nb=k['bootstrap'],caps=m['caps'],shapes=r['num_distinct_shapes'],plan=len(p))
    c['rot']=collections.Counter(e['mnt_cap'] for e in E if e['op_kind']=='rotate')
    c['rotk']=collections.Counter(int(re.search(r'__B(\d+)__',e['crs_id'])[1]) for e in p if e['op_kind']=='rotate')
    c['reg']=len({(e['rgn_id'],e['limb_index']) for e in E if e['rgn_id']>=0 and e['op_kind'] in PT})
    c['drop']=sum(1 for e in E if e['op_kind']=='rescale' and e['limb_index']==0)
    c['rk']=sum(1 for e in p if e['op_kind'] in('rescale','rescale_dropped')); c['mk']=sum(1 for e in p if e['op_kind'] in('mpks_digit','mpks_combine'))
    c['mp']=k['mpks_digit']+k['mpks_combine']; c['mr']=k['mpks_range_d']+k['mpks_range_x']
    c['lev']=sum(c['rot'].values())+k['rescale']+c['drop']+k['modswitch']+c['mp']+c['mr']+c['reg']
    return c
for name,d,s,f,w,kb,b,qp in CFG:
    c=load(d,s); k=c['k']; out=[]
    for tag,sp in (('low',.7),('mid',1.),('high',1.4)):
        r=lambda x:4*f*(2.4e6+1.9e6*x); KB=Bcon*kb
        work=sum(v*r(x) for x,v in c['rot'].items())+k['rescale']*4*f*3.77e6+c['drop']*4*f*2.9e6+c['mp']*7e6+c['mr']*16e6
        g=work+(k['add']+k['mulcp']+k['addcp']+k['negate']+k['modswitch'])*2*N+k['mul']*5*N
        tbL=(sum(v*r(x) for x,v in c['rotk'].items())+c['rk']*4*f*3.77e6+c['mk']*7e6)*KB/1e12*sp
        S1=BT['serial']*8*b['t']*sp; comp=S1*(1-BT['load']/BT['serial']); tb1=BT['tb']*8*b['c']*sp; pr=BT['proofs']*b['p']*sp
        SL=g/(Kn/w)*sp; cold=c['nb']*pr*(tb1*1e12/(BT['keys']*b['p']*sp))/.287e9+work*KB*sp/.287e9
        out.append(dict(tag=tag,pr=c['lev']+c['nb']*pr,g=g*sp/1e12,crs=tbL+tb1,one=S1/SPEEDUP/DAY,flo=(c['nb']*comp+SL)/8/DAY,est=(c['nb']*S1+SL)/SPEEDUP/DAY,ceil=(c['nb']*comp+cold+SL)/DAY/365,top=r(max(c['rot']))*KB/1e9*sp,ver=(c['lev']+c['nb']*pr)*.206*4/DAY))
    L,M,H=out
    print(f"{name}\n  compiled   {c['nb']} bootstraps; log2(QP) ~{qp}; K={len(c['caps'])} caps {tuple(c['caps'])}; ct-ct mul {k['mul']//max(1,1) and 0 or 0}".rstrip(' 0;').replace('; ct-ct mul','') )
    print(f"             rotate limb-proofs {sum(c['rot'].values()):,}; rescale {k['rescale']:,}; region boards {c['reg']:,} ({c['shapes']} shapes); leveled proofs {c['lev']:,}; plan keys {c['plan']:,}")
    print(f"  projected  proofs {M['pr']:,.0f} ({L['pr']:,.0f}-{H['pr']:,.0f}); leveled gates {M['g']:.1f} T ({L['g']:.1f}-{H['g']:.1f})")
    print(f"             CRS {M['crs']:.0f} TB ({L['crs']:.0f}-{H['crs']:.0f}); largest key ~{M['top']:.0f} GB; one bootstrap {M['one']:.1f} d")
    print(f"             floor {M['flo']:.0f} d ({L['flo']:.0f}-{H['flo']:.0f}); estimate {M['est']:.0f} d ({L['est']:.0f}-{H['est']:.0f}); ceiling {M['ceil']:.1f} y ({L['ceil']:.1f}-{H['ceil']:.1f}); verify ~{M['ver']:.1f} d\n")
