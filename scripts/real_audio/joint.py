import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
res=pickle.load(open(f"/tmp/scan_{sys.argv[1]}.pkl","rb"))
t=np.arange(len(res[0][7]))*0.4+1.0; hop=0.4
fmt=lambda ts: dt.datetime.fromtimestamp(ts,dt.timezone.utc).strftime("%H:%M:%S")
out=[]
for ia,A in enumerate(res):
    for B in res:
        d_mod=B[4]-A[4]
        if not (895<=d_mod<=945): continue
        sh=int(round(d_mod/hop)); SA,SB=A[7],B[7]
        n=len(SA)-sh
        if n<100: continue
        J=SA[:n]+SB[sh:sh+n]
        med=np.median(J); mad=1.4826*np.median(np.abs(J-med)); k=int(np.argmax(J)); z=(J[k]-med)/mad
        out.append((z,t[k],A[1],A[2],A[3],A[4],A[5],A[6],B[1],B[2],B[3],B[5],B[6],d_mod,float(A[8][k]),float(B[8][k+sh])))
out.sort(reverse=True)
print("pares con desfase modelado 895–945 s:",len(out))
for r in out[:12]:
    z,tk,ia,ta,ca,Ta,da,va,ib,tb,cb,db,vb,dm,f0a,f0b=r
    print(f"z={z:5.1f} t_rec(A)={tk:7.1f} | A {ia}({ta or '?'}) CPA {fmt(Ta)}UTC d={da:5.0f} v={va:4.0f} f0={f0a:5.1f} -> B {ib}({tb or '?'}) d={db:5.0f} v={vb:4.0f} f0={f0b:5.1f} | Δmod {dm:.0f} s")
