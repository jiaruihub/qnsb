"""Check for plan item T2: mean drift alone cannot protect coherent estimation.

The reward law is held fixed at every round (so V_T = 0 and classical sampling is
unaffected), but the oracle's completion alternates: O_t = O R^(t mod 2), where
R = 2|0><0| - I fixes the initialization state and negates its complement.
Every O_t prepares the same reward state, yet a Grover iterate whose inverse and
forward calls fall on consecutive rounds collapses to a single reflection, so
canonical amplitude estimation returns 0 or 1 with Pr[1] = p, the law of one
classical sample.

Run:  python3 qae_alternating_completion.py
Expected (m = 6 phase bits, about 127 oracle calls): mean absolute error about
0.04 with a fixed completion; 0.32 (p = 0.2) and 0.47 (p = 0.37) with
alternating completions, whose outputs are exactly {0, 1} with Pr[1] = p.
"""
import numpy as np
# system basis: 0=init, 1=v-, 2=v+ ; reward law fixed: Pr[v+]=p
def givens(p):
    phi=np.array([0,np.sqrt(1-p),np.sqrt(p)],complex)
    e0=np.array([1,0,0],complex)
    return np.eye(3)-np.outer(e0,e0)-np.outer(phi,phi)+np.outer(phi,e0)-np.outer(e0,phi)   # canonical completion: |0>->|phi>, |phi>->-|0>
R=2*np.outer(np.eye(3)[0],np.eye(3)[0])-np.eye(3)          # fixes |init>, flips its complement
S0=np.eye(3)-2*np.outer(np.eye(3)[0],np.eye(3)[0]); Sx=np.eye(3)-2*np.outer(np.eye(3)[2],np.eye(3)[2])
def qae(p,m,alternate):
    O=givens(p); Ot=lambda t: O@np.linalg.matrix_power(R,t%2) if alternate else O
    M=2**m; st=np.zeros((M,3),complex); st[:,:]=0
    t=0; psi=Ot(t)@np.array([1,0,0],complex); t+=1
    st[:,:]=psi[None,:]/np.sqrt(M)                            # H^m on phase register
    for j in range(m):                                         # controlled Q^(2^j), control = bit j
        for _ in range(2**j):
            Q=-(Ot(t+1)@S0@Ot(t).conj().T)@Sx; t+=2            # inverse call at round t, forward call at t+1
            ctrl=((np.arange(M)>>j)&1).astype(bool)
            st[ctrl]=st[ctrl]@Q.T
    F=np.exp(-2j*np.pi*np.outer(np.arange(M),np.arange(M))/M)/np.sqrt(M)   # inverse QFT
    st=F@st; prob=(np.abs(st)**2).sum(1)
    est=np.sin(np.pi*np.arange(M)/M)**2
    return prob,est,t
for p in [0.2,0.37]:
    for alt in [False,True]:
        prob,est,t=qae(p,6,alt)
        mean_abs_err=(prob*np.abs(est-p)).sum(); support=sorted(set(np.round(est[prob>1e-9],3)))
        print(f"p={p} alternating={alt}: oracle calls~{t}, E|err|={mean_abs_err:.4f}, Pr[est=1]={prob[np.isclose(est,1)].sum():.3f}, outputs={support[:6]}{'...' if len(support)>6 else ''}")
