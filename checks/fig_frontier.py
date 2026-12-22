import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v6lib import Game, groups_eq
g = Game(R=3, L=0, W=5, P=1, pi=0.3, a0=0.0, tau=0.25); mo = g.mo()
Kn = 1.0658; Kb = g.Kbar(); Ups = g.UpsH()
Hs = np.r_[np.linspace(0.01, 0.1, 10), np.linspace(0.12, 1, 23)]
E = []
for H in Hs:
    best = -1
    for n in range(1, int(np.floor(1/H+1e-9))+1):
        w = np.sqrt(H/n)
        if n*w <= 1+1e-12:
            m, _ = groups_eq(g, [w]*n, rest=1-n*w); best = max(best, m-mo)
    # two unequal groups, coarse
    for a in np.linspace(0.05, 0.95, 19):
        w1 = np.sqrt(H*a); w2 = np.sqrt(H*(1-a))
        if w1+w2 <= 1:
            m, _ = groups_eq(g, [w1, w2], rest=1-w1-w2); best = max(best, m-mo)
    E.append(best)
E = np.array(E); np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frontier.csv'), np.c_[Hs, E], delimiter=',', header='H,Estar_lower', comments='')
print("max E/H", (E/Hs).max(), "at H", Hs[np.argmax(E/Hs)])
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.edgecolor':'#666666','axes.labelcolor':'#191919',
                     'xtick.color':'#666666','ytick.color':'#666666'})
fig, ax = plt.subplots(figsize=(4.6, 3.1), dpi=200)
x = np.linspace(0, 1, 200)
ax.plot(x, Kb*x, color='#00b894', lw=1.6, ls=(0,(4,2)), label=r'$\bar K H_\infty$, Theorem 23(iv)')
ax.plot(x, Kn*x, color='#f47230', lw=1.6, ls=(0,(1,1.5)), label=r'$K^\natural H_\infty$, new bound')
ax.plot(x, Ups*x, color='#f2a600', lw=1.2, ls=(0,(6,2,1,2)), label=r'$\Upsilon_H H_\infty$, small-group slope')
ax.plot(Hs, E, color='#257de0', lw=2.0, marker='o', ms=3.2, mec='white', mew=0.6, zorder=5, label='attained by constructions')
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.15)
ax.set_xlabel(r'Herfindahl index $H_\infty(\Xi)$'); ax.set_ylabel(r'excess cooperation $\bar\Xi - m^\circ$')
ax.legend(loc='lower right', frameon=False, fontsize=7.5, handlelength=2.6)
ax.grid(color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig', 'fig_frontier.pdf')); pass
