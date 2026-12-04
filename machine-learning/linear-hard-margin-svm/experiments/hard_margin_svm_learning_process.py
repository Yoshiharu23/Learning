# -*- coding: utf-8 -*-
"""hard_margin_svm_learning_process

初回移行元: machine-learning/linear-hard-margin-svm/notebooks/hard_margin_svm_learning_process.ipynb
今後の実装はこのPythonファイルを編集する。Notebookは参考スナップショット。
図はresults/以下に保存。LEARNING_OUTPUT_DIRで保存先を変更できる。
対話表示する場合はLEARNING_SHOW_PLOTS=1を設定する。
"""
from pathlib import Path as _LearningPath
import os as _learning_os
import matplotlib as _learning_matplotlib
if _learning_os.environ.get('LEARNING_SHOW_PLOTS') != '1':
    _learning_matplotlib.use('Agg')
import matplotlib.pyplot as _learning_plt

_learning_output = _LearningPath(_learning_os.environ.get(
    'LEARNING_OUTPUT_DIR',
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'hard_margin_svm_learning_process')
))
_learning_output.mkdir(parents=True, exist_ok=True)
_learning_figure_count = 0
_learning_original_show = _learning_plt.show

def _learning_save_figures(*args, **kwargs):
    global _learning_figure_count
    for _number in _learning_plt.get_fignums():
        _learning_figure_count += 1
        _learning_plt.figure(_number).savefig(
            _learning_output / f'figure-{_learning_figure_count:02d}.png',
            dpi=120, bbox_inches='tight'
        )
    if _learning_os.environ.get('LEARNING_SHOW_PLOTS') == '1':
        _learning_original_show(*args, **kwargs)
    else:
        _learning_plt.close('all')

_learning_plt.show = _learning_save_figures



# %% Notebook cell 3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

np.set_printoptions(precision=5, suppress=True)

X = np.array([
    [ 1.2,  1.3], [ 2.3,  0.4], [ 1.8,  2.8], [ 3.0,  1.8], [ 2.6, -1.0],
    [-1.2, -1.5], [-2.4,  0.2], [-1.5,  2.4], [-3.0,  1.5], [-2.7, -1.6]
], dtype=float)
y = np.array([+1]*5 + [-1]*5, dtype=float)
n_samples = len(X)

fig, ax = plt.subplots(figsize=(7.1, 5.5))
for label, color, mark in [(1, 'tab:blue', 'o'), (-1, 'tab:orange', '^')]:
    mask = y == label
    ax.scatter(X[mask,0], X[mask,1], c=color, marker=mark, s=105,
               edgecolors='black', linewidths=.65, label=f'class {label:+.0f}')
for k, (a, b) in enumerate(X):
    ax.annotate(str(k), (a, b), xytext=(6, 6), textcoords='offset points', fontsize=9)
ax.set(xlabel='x1', ylabel='x2', title='Only 10 training samples (indices 0-9)')
ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2); ax.legend()
plt.show()


# %% Notebook cell 5
Z = X * y[:, None]
H = Z @ Z.T
print('H shape:', H.shape)
print('H eigenvalues:', np.linalg.eigvalsh(H).round(7))
print('min eigenvalue (numerical):', np.linalg.eigvalsh(H).min())


def dual_value(lam):
    return float(np.sum(lam) - 0.5 * lam @ H @ lam)

def dual_grad(lam):
    return np.ones(len(lam)) - H @ lam

def reconstruct_w(lam):
    return (lam * y) @ X


# %% Notebook cell 7
def pair_candidate(lam, i, j, tol=1e-12):
    d = np.zeros_like(lam)
    d[i] = 1.0
    d[j] = -y[i] / y[j]
    a = float(dual_grad(lam) @ d)
    q = float(d @ H @ d)

    # Feasible interval for lambda + t*d >= 0.
    lo, hi = -np.inf, np.inf
    for k in (i, j):
        bound = -lam[k] / d[k]
        if d[k] > 0:
            lo = max(lo, bound)
        else:
            hi = min(hi, bound)
    if lo > hi + 1e-12:
        return None

    if q > tol:
        t = np.clip(a / q, lo, hi)
    else:
        # With q~0 and bounded direction, move to the better endpoint.
        if abs(a) < tol:
            t = 0.0
        elif a > 0 and np.isfinite(hi):
            t = hi
        elif a < 0 and np.isfinite(lo):
            t = lo
        else:
            return None
    gain = a*t - 0.5*q*t*t
    return float(gain), float(t), d


def fit_dual_pairs(max_steps=15000, tol=1e-12):
    lam = np.zeros(len(y))  # feasible: lambda>=0, y^T lambda = 0
    history = [dict(lam=lam.copy(), pair=None, gain=0., D=dual_value(lam))]
    for step in range(max_steps):
        best = (0.0, None, None, None)
        for i in range(len(y)):
            for j in range(i+1, len(y)):
                candidate = pair_candidate(lam, i, j)
                if candidate is not None and candidate[0] > best[0]:
                    best = (candidate[0], i, j, candidate)
        gain, i, j, candidate = best
        if gain < tol:
            break
        _, t, d = candidate
        lam = lam + t * d
        lam[np.abs(lam) < 1e-12] = 0.0
        history.append(dict(lam=lam.copy(), pair=(i,j), gain=gain, D=dual_value(lam)))
    return history

history = fit_dual_pairs()
print('updates:', len(history)-1)
print('final dual objective:', history[-1]['D'])
print('final lambdas:', history[-1]['lam'])
assert np.all(history[-1]['lam'] >= -1e-9)
assert abs(y @ history[-1]['lam']) < 1e-8
assert np.all(np.diff([h['D'] for h in history]) >= -1e-9)


# %% Notebook cell 9
def compute_bias(w, lam=None, final=False):
    if np.linalg.norm(w) < 1e-12:
        return 0.0
    if final and lam is not None:
        ids = np.flatnonzero(lam > 1e-7)
        if len(ids):
            return float(np.mean(y[ids] - X[ids] @ w))
    return float(-0.5*(np.min(X[y>0] @ w)+np.max(X[y<0] @ w)))


def plot_state(step, ax=None, final=False):
    rec = history[step]
    lam = rec['lam']; w = reconstruct_w(lam)
    b0 = compute_bias(w, lam, final=final)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5.5))
    for lab,color,marker in [(1,'tab:blue','o'),(-1,'tab:orange','^')]:
        mask = y==lab
        ax.scatter(X[mask,0],X[mask,1],s=85,marker=marker,c=color,
                   edgecolors='black',linewidths=.6)
    for idx, p in enumerate(X):
        ax.annotate(str(idx), p, xytext=(5,6), textcoords='offset points',fontsize=8)
    sx = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 350)
    sy = np.linspace(X[:,1].min()-1, X[:,1].max()+1, 350)
    if np.linalg.norm(w)>1e-10:
        xx, yy = np.meshgrid(sx, sy)
        scores = w[0]*xx + w[1]*yy + b0
        ax.contour(xx, yy, scores, levels=[-1,0,1],
                   colors=['gray','black','gray'],linestyles=['--','-','--'],linewidths=[1.2,2.2,1.2])
        signed = y * (X@w+b0)
        violating = signed < 1-1e-5
        if np.any(violating):
            ax.scatter(X[violating,0],X[violating,1],s=210,
                       facecolors='none',edgecolors='crimson',linewidths=1.9)
    sv = lam>1e-7
    if np.any(sv):
        ax.scatter(X[sv,0],X[sv,1],s=260,facecolors='none',
                   edgecolors='forestgreen',linewidths=2.1)
    if rec['pair'] is not None:
        for k in rec['pair']:
            ax.scatter(*X[k],s=370,marker='s',facecolors='none',
                       edgecolors='purple',linewidths=1.5)
    ax.set(xlim=(sx.min(),sx.max()),ylim=(sy.min(),sy.max()),
           xlabel='x1',ylabel='x2',
           title=f"step {step} / {len(history)-1},  D={rec['D']:.6f},  ||w||={np.linalg.norm(w):.4f}")
    ax.grid(alpha=.15); ax.set_aspect('equal', adjustable='box')
    return ax

# Green rings: lambda>0, red rings: margin violation, purple squares: last updated pair.
selected = sorted(set([0,1,2,3,5,10,20,40,len(history)-1]) & set(range(len(history))))
fig, axs = plt.subplots(2, int(np.ceil(len(selected)/2)),
                        figsize=(4.8*int(np.ceil(len(selected)/2)), 9), squeeze=False)
for ax in axs.ravel(): ax.axis('off')
for ax, k in zip(axs.ravel(), selected):
    ax.axis('on'); plot_state(k, ax=ax, final=(k==len(history)-1))
plt.tight_layout(); plt.show()


# %% Notebook cell 11
STEP = min(5, len(history)-1)  # ← ここを変更する
rec = history[STEP]
print('last updated pair:', rec['pair'])
print('lambda:', rec['lam'])
print('dual objective:', rec['D'])
print('w:', reconstruct_w(rec['lam']))
plot_state(STEP, final=(STEP==len(history)-1))
plt.show()


# %% Notebook cell 13
LAMS = np.array([r['lam'] for r in history])
DS = np.array([r['D'] for r in history])
fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,4.2))
ax1.plot(DS, lw=2); ax1.set(title='Dual objective rises',xlabel='pair update',ylabel='D(lambda)')
for i in range(len(y)):
    ax2.plot(LAMS[:,i], label=f'{i} ({int(y[i]):+d})')
ax2.set(title='Dual variables',xlabel='pair update',ylabel='lambda_i')
ax2.legend(ncol=2,fontsize=8)
for ax in (ax1,ax2): ax.grid(alpha=.25)
plt.tight_layout(); plt.show()


# %% Notebook cell 15
def objective_min(lam):
    return -dual_value(lam)

def jac_min(lam):
    return -dual_grad(lam)

res = minimize(objective_min, np.zeros(n_samples), jac=jac_min,
               method='SLSQP', bounds=[(0,None)]*n_samples,
               constraints=[{'type':'eq','fun':lambda l: float(y@l),
                             'jac':lambda l: y}],
               options={'ftol':1e-12,'maxiter':20000})
assert res.success, res.message
lam_star = res.x
w_star = reconstruct_w(lam_star)
sv_ids = np.flatnonzero(lam_star > 1e-7)
b_star = compute_bias(w_star, lam_star, final=True)

print('SLSQP success:', res.message)
print('D(Pair ascent) =', dual_value(history[-1]['lam']))
print('D(SLSQP)       =', dual_value(lam_star))
print('difference     =', abs(dual_value(history[-1]['lam'])-dual_value(lam_star)))
print('w*, w0*        =', w_star, b_star)
print('support indices=', sv_ids)
print('margin width 2/||w|| =', 2/np.linalg.norm(w_star))
assert abs(dual_value(history[-1]['lam'])-dual_value(lam_star)) < 1e-5


# %% Notebook cell 17
margins = y*(X@w_star+b_star)
slack_hard = margins-1
kkt_product = lam_star * slack_hard
print(' idx | label |    lambda | y*g(x) | lambda*(y*g-1) | SV')
print('-'*72)
for k in range(n_samples):
    print(f'{k:4d} | {y[k]:+5.0f} | {lam_star[k]:9.6f} | {margins[k]:6.4f} | '
          f'{kkt_product[k]:15.3e} | {lam_star[k]>1e-7}')
print('min margin          :', margins.min())
print('lambda^T*y          :', lam_star@y)
print('max complementarity :', np.max(np.abs(kkt_product)))
print('primal objective    :', 0.5*(w_star@w_star))
print('dual objective      :', dual_value(lam_star))
print('duality gap         :', 0.5*(w_star@w_star)-dual_value(lam_star))
assert margins.min() >= 1-1e-5
assert np.max(np.abs(kkt_product)) < 1e-5
assert abs((0.5*w_star@w_star)-dual_value(lam_star)) < 1e-5


# %% Notebook cell 19
ax = plot_state(len(history)-1, final=True)
ax.set_title('Hard-margin SVM optimum (green rings: support vectors)')
plt.show()


# %% Notebook cell 21
def perceptron_fit(X,y,eta=1.0,max_epochs=1000):
    wp=np.zeros(X.shape[1]); bp=0.0
    updates=0
    for epoch in range(max_epochs):
        mistakes=0
        for xk,yk in zip(X,y):
            if yk*(wp@xk+bp)<=0:
                wp+=eta*yk*xk; bp+=eta*yk
                updates+=1; mistakes+=1
        if mistakes==0: break
    return wp,bp,updates

wp,bp,nupd = perceptron_fit(X,y)
print('perceptron w,b,updates:',wp,bp,nupd)
print('perceptron min signed distance:', np.min(y*(X@wp+bp))/np.linalg.norm(wp))
print('SVM min signed distance:', 1/np.linalg.norm(w_star))
fig,ax=plt.subplots(figsize=(7,5.5))
for lab,col,marker in [(1,'tab:blue','o'),(-1,'tab:orange','^')]:
    mask=y==lab;ax.scatter(X[mask,0],X[mask,1],c=col,marker=marker,s=95,edgecolor='black')
xx,yy=np.meshgrid(np.linspace(-4.5,4.5,200),np.linspace(-3,4,200))
ax.contour(xx,yy,wp[0]*xx+wp[1]*yy+bp,levels=[0],colors=['tab:purple'],linewidths=2)
ax.contour(xx,yy,w_star[0]*xx+w_star[1]*yy+b_star,levels=[0],colors=['black'],linewidths=2)
ax.plot([],[],color='tab:purple',label='perceptron')
ax.plot([],[],color='black',label='SVM maximum margin')
ax.set(xlabel='x1',ylabel='x2',title='Two correct separators need not have same margin')
ax.legend();ax.grid(alpha=.2);ax.set_aspect('equal',adjustable='box');plt.show()


# %% Notebook cell 24
history_lambdas = np.array([record['lam'] for record in history])
history_objectives = np.array([record['D'] for record in history])
equality_residual = float(np.max(np.abs(history_lambdas @ y)))
assert history_lambdas.min() >= -1e-9
assert equality_residual < 1e-8
assert np.all(np.diff(history_objectives) >= -1e-9)
print('all-step equality residual:', equality_residual)
print('smallest objective increase:', np.diff(history_objectives).min())

verification = {}
for name, coefficients in [('pair_ascent', history[-1]['lam']), ('slsqp', lam_star)]:
    weights = reconstruct_w(coefficients)
    bias = compute_bias(weights, coefficients, final=True)
    signed_margins = y * (X @ weights + bias)
    primal = float(0.5 * (weights @ weights))
    dual = dual_value(coefficients)
    complementarity = float(np.max(np.abs(coefficients * (signed_margins - 1))))
    assert coefficients.min() >= -1e-9
    assert abs(y @ coefficients) < 1e-8
    assert signed_margins.min() >= 1 - 1e-5
    assert complementarity < 1e-5
    assert abs(primal - dual) < 1e-5
    verification[name] = dict(
        min_margin=float(signed_margins.min()),
        max_complementarity=complementarity,
        absolute_duality_gap=abs(primal - dual),
    )
    print(name, verification[name])

assert np.allclose(reconstruct_w(history[-1]['lam']), w_star, atol=1e-5, rtol=0)
assert abs(dual_value(history[-1]['lam']) - dual_value(lam_star)) < 1e-5
print('All learning-process checks passed.')
