#!/usr/bin/env python3
# I/O breakdown table: per-workload proving and I/O shares from the logs of a profiled
# overnight.sh pass (HECATE_CUDA_PROF=1) plus nvidia-smi dmon. Shares are percent of GPU time
# (prove wall x 8). Columns used by the table: H, resp (query), board (witness), load (key
# read + pin), GB/s, memcpy (CUDA copies) and mem% (dmon memory-controller utilisation).
#   python3 reproductions/io_summary.py <dir with dmon.log and one sub-directory per workload>
# io_profile.sh makes such a directory and runs this on it; camera_ready_final_tables.sh ran
# it on its final_ioprof directory.
import re,sys,os,collections,datetime as dt,statistics as st
O=sys.argv[1]; W=[("2-layer NN","atapoor"),("LR Inference","lr_inference"),("LR Training","lr_training"),("Sobel","sobel"),("Harris","harris"),("LeNet-5","lenet5")]
ts=lambda s:dt.datetime.strptime(s,"%Y-%m-%d %H:%M:%S")
dm=[]
for l in open(f"{O}/dmon.log",errors="ignore"):
    f=l.split()
    if len(f)<8 or l[0]=='#' or not f[0][0].isdigit(): continue
    try: dm.append((ts(f[0][:4]+"-"+f[0][4:6]+"-"+f[0][6:8]+" "+f[1]),int(f[2]),*[float(x) if x not in('-',) else 0. for x in f[3:]]))
    except ValueError: pass
for name,d in W:
    P=f"{O}/{d}/prove.log"; R=f"{O}/{d}/run.log"
    if not os.path.exists(P): print(name,"(no prove.log)"); continue
    c=collections.Counter(); wall=None; n=0
    for l in open(P,errors="ignore"):
        l=l.replace('\r','\n')
        for l in l.split('\n'):
            m=re.search(r'\(leave\) ([A-Za-z0-9 ,()+_-]+?)\s*\[([0-9.]+)s',l)
            if m:
                k=m[1]
                if k.startswith('Call to r1cs lattice snark prover'): c['prov']+=float(m[2])
                elif k.startswith('Compute H'): c['H']+=float(m[2])
                elif k.startswith('Generating response'): c['resp']+=float(m[2])
            m=re.search(r'\[crs-load\] vec ([0-9.]+) GB',l)
            if m: c['gb']+=float(m[1])
            m=re.search(r'\[crs-load\] enc_qs=(\d+)ms matrices\+key=(\d+)ms',l)
            if m: c['load']+=(int(m[1])+int(m[2]))/1e3
            m=re.search(r'\[crs-pin\].* in ([0-9.]+) s',l)
            if m: c['load']+=float(m[1])
            m=re.search(r'\[proof-timing\].*board\+witness=(\d+)ms',l)
            if m: c['bw']+=int(m[1])/1e3
            m=re.search(r'\[cuda-prof-io\] h2d ([0-9.]+)s/\d+ \(([0-9.]+) GB\)  d2h ([0-9.]+)s/\d+ \(([0-9.]+) GB\)',l)
            if m: c['h2ds']+=float(m[1]);c['h2d']+=float(m[2]);c['d2hs']+=float(m[3]);c['d2h']+=float(m[4]);n+=1
            m=re.search(r'\[cuda-prof\] .*memcpy ([0-9.]+)s/\d+ \(([0-9.]+) GB\)',l)
            if m: c['mcs']+=float(m[1]); c['mcgb']+=float(m[2]); c['nsrv']+=1
            m=re.search(r'latency \(s\): ([0-9.]+)',l)
            if m: wall=float(m[1])
    a=b=None
    if os.path.exists(R):
        for l in open(R,errors="ignore"):
            m=re.match(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)',l)
            if m and re.search(r'6/8 prove|6/7 prove|prove$',m[2]) and a is None: a=ts(m[1])
            if m and re.search(r'7/8 verify|verify',m[2]) and a and b is None: b=ts(m[1])
    rx=mem=None
    if dm and a and b:
        s=[x for x in dm if a<=x[0]<=b]
        if s:
            # columns after gpu id: sm mem enc dec jpg ofa rxpci txpci (MB/s); take by position from the end
            t=collections.defaultdict(float)
            for x in s: t[x[0]]+=x[-2]
            rx=st.mean(t.values())/1e3; mem=st.mean(x[3] for x in s)
    g=(wall or 0)*8 or 1
    p1=lambda v:f"{100*v/g:5.1f}"
    print("%-13s wall %6.1f gpu_s %7.0f | prove %s H %s resp %s board %s prove+board %s load %s | memcpy_s %6.1f (%s%%) memcpy_GB %6.0f h2d_GB %6.0f | load_GB %5.0f GB/s %.2f mem%% %s servers %d"%(name,wall or 0,g,p1(c['prov']),p1(c['H']),p1(c['resp']),p1(c['bw']),p1(c['prov']+c['bw']),p1(c['load']),c['mcs'],p1(c['mcs']).strip(),c['mcgb'],c['h2d'],c['gb'],c['gb']/max(c['load'],1),"-" if mem is None else f"{mem:.1f}",c['nsrv']))

