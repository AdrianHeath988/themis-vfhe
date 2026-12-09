#!/usr/bin/env bash
# Trace, compile and RUN one bisection stage with no vFHE sink -- pure FHE, no keygen,
# no proving. Prints the FHE result against the plaintext model for that stage.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
cd $HECATE/examples
export ZKDBG_STAGE=${1:-poly}
python3 benchmarks/zkDebug.py >/dev/null 2>&1 || { echo "trace FAILED"; exit 1; }
$HECATE/build/bin/hecate-opt --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config=$HECATE/profiled_LATTIGO_CPU.json --waterline=30 \
  traced/zkDebug.mlir -o optimized/dacapo/zkDebug.30.mlir >/dev/null 2>&1 || { echo "compile FAILED"; exit 1; }
python3 - <<'EOF'
import hecate as hc, json, numpy as np, os, random, sys
from pathlib import Path
sys.argv=['d','dacapo','30','LATTIGO','CPU']; hc.setLibnHW(sys.argv)
st=os.environ["ZKDBG_STAGE"]
hevm=hc.HEVM(); hevm.load("traced/_hecate_ZKDebug.cst","optimized/dacapo/zkDebug.30._hecate_ZKDebug.hevm")
slots=json.load(open(Path('..')/'profiled_LATTIGO_CPU.json'))["polynomialDegree"]>>1
random.seed(100); S=0.2
x=[random.uniform(-S,S) for _ in range(slots)]; w=[random.uniform(-S,S) for _ in range(slots)]
hevm.setInput(0,x); hevm.setInput(1,w); hevm.run()
r=np.array(hevm.getOutput()[0][:slots])
acc=np.array(x)*np.array(w)
for i in range(9): acc=acc+np.roll(acc,-(1<<(8-i)))
z=acc+0.01; z2=z*z; z3=z2*z; z4=z2*z2; z5=z4*z; z7=z4*z3; z8=z4*z4
t1=0.15012*z
ctsum=t1+(-0.00159)*z3+0.00004*z5+(-0.0000002)*z7+0.00000001*z8
t3=(-0.00159)*z3
exp={"dot":acc,"z":z,"z2":z2,"z4":z4,"t1":t1,
     "t3":t3,"add2":t1+t3,"add2rev":t1+t3,"addsame":t3+0.00002*z3,
     "sumct":ctsum,"polyrev":0.5+ctsum,
     "poly":0.5+ctsum}[st]
m=np.abs(exp)>1e-12
ratio=(r[m]/exp[m]) if m.any() else np.array([np.nan])
rms=float(np.sqrt(np.mean((r-exp)**2)))
print(f"  {st:5s} ratio mean={ratio.mean():.5f} sd={ratio.std():.2e}  rms={rms:.4e}  res[0]={r[0]:.6f} exp[0]={exp[0]:.6f}")
EOF
