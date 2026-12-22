import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import roots_jacobi
from concentration import Lambda_T, ell_T, H_T
# Corollary 13 example: S=.6, q=.3, strangers .2,.5,.85 equal weights
pts=[.2,.5,.85]; w=[.7/3]*3
print("u_T:", [round(.3+Lambda_T(pts,w,.6,T),4) for T in range(1,8)], "(paper: .903 .823 .693 .5445 .501 then .300)")
print("with clones:", [round(.3+.7*.25+Lambda_T([.2,.85],[.7*.375]*2,.6,T),4) for T in range(1,6)], "(paper: .934 .789 .717 then .475)")
# two-group example
print("two-group ell_T at .865:", [round(ell_T([.865,.010],[.5,.5],.865,T),4) for T in range(1,5)])
# Beta(2,3) mixture vs LP: u3=0.581675, u12=0.459296
N=80; t,wj = roots_jacobi(N, 2, 1)   # weight (1-t)^2 (1+t)^1 on [-1,1] -> Beta(2,3) on [0,1] via y=(1+t)/2: y^1 (1-y)^2
y=(1+t)/2; wb=wj/wj.sum()
pts=np.r_[y,.2,1.0]; ww=np.r_[.5*wb,.1,.05]
print("Beta mixture u3,u12:", round(.35+Lambda_T(pts,ww,.6,3),6), round(.35+Lambda_T(pts,ww,.6,12),6), "(paper .581675 .459296)")
print("H_T monoculture:", H_T([.4],[1],8), " two equal groups:", [round(H_T([.3,.7],[.5,.5],T),4) for T in (1,2,4)])
