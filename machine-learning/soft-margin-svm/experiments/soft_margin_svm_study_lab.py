# -*- coding: utf-8 -*-
"""soft_margin_svm_study_lab

初回移行元: machine-learning/soft-margin-svm/notebooks/soft_margin_svm_study_lab.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'soft_margin_svm_study_lab')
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
from sklearn.svm import SVC
from sklearn.datasets import make_moons

np.set_printoptions(precision=5, suppress=True)
print("環境の準備ができました")


# %% Notebook cell 5
scores = np.array([1.5, 1.0, 0.4, 0.0, -0.3])  # b_k*g(x_k)
xi = np.maximum(0.0, 1.0 - scores)
print("符号付きスコア     スラックxi       解釈")
for s, z in zip(scores, xi):
    category = "マージン外側/境界" if z == 0 else ("マージン内(正解)" if z < 1 else ("決定境界" if z == 1 else "誤分類"))
    print(f"{s:>10.2f}          {z:>5.2f}          {category}")
xx = np.linspace(-0.8, 2, 280)
plt.figure(figsize=(7,3.5))
plt.plot(xx, np.maximum(0,1-xx), label='hinge loss = max(0, 1 - b*g)')
plt.axvline(0, color='gray', ls='--', label='decision boundary')
plt.axvline(1, color='gray', ls=':', label='margin boundary')
plt.scatter(scores, xi, zorder=4)
plt.xlabel('signed score b*g(x)'); plt.ylabel('minimum slack xi'); plt.legend();plt.grid(alpha=.25);plt.show()


# %% Notebook cell 7
X5 = np.array([[-2.0],[-1.0],[0.0],[0.0],[2.0]])
y5 = np.array([-1,-1,1,-1,1])
C5 = 1.0
small = SVC(kernel='linear', C=C5, tol=1e-10).fit(X5,y5)
w5 = small.coef_.ravel(); b05 = float(small.intercept_[0])
s5 = y5 * small.decision_function(X5)
xi5 = np.maximum(0, 1-s5)
alpha5 = np.zeros(len(y5))
alpha5[small.support_] = np.abs(small.dual_coef_.ravel())
print('w=', w5, 'w0=', b05)
print('k   x     label   b*g      xi      alpha')
for k in range(len(y5)):
    print(f'{k+1:1d} {X5[k,0]:6.1f} {y5[k]:5d} {s5[k]:8.4f} {xi5[k]:8.4f} {alpha5[k]:9.5f}')
print('objective =', 0.5*w5@w5 + C5*xi5.sum())
print('support indices (1-origin) =', small.support_+1)


# %% Notebook cell 10
G5 = X5 @ X5.T
H5 = (y5[:,None]*y5[None,:]) * G5
print('Gram G =\n',G5)
print('H =\n',H5)
print('H の固有値 =',np.linalg.eigvalsh(H5))
print('alpha の等式制約 =',alpha5 @ y5)
print('alpha の範囲 =',alpha5.min(), alpha5.max())
assert np.linalg.eigvalsh(H5).min() > -1e-8


# %% Notebook cell 12
def solve_dual_qp(X, y, C):
    y = np.asarray(y, dtype=float)
    H = (y[:,None]*y[None,:]) * (X @ X.T)
    n = len(y)
    objective = lambda a: 0.5*a @ H @ a - a.sum()
    gradient = lambda a: H @ a - np.ones(n)
    result = minimize(objective, np.zeros(n), jac=gradient,
                      method='SLSQP', bounds=[(0, C)]*n,
                      constraints=[{'type':'eq','fun':lambda a: a @ y,
                                    'jac':lambda a: y}],
                      options={'ftol':1e-12,'maxiter':3000})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, H, result

alpha_qp, H_qp, result = solve_dual_qp(X5, y5, C5)
w_qp = ((alpha_qp*y5)[:,None]*X5).sum(axis=0)
print('QP alpha=',alpha_qp)
print('sklearn alpha=',alpha5)
print('QP w=',w_qp,' sklearn w=',w5)
print('max |alpha difference|=',np.max(np.abs(alpha_qp-alpha5)))
print('constraint alpha @ y =',alpha_qp @ y5)
assert np.allclose(w_qp, w5, atol=2e-4)
assert np.isclose(alpha_qp @ y5,0,atol=1e-6)


# %% Notebook cell 14
gamma5 = C5-alpha5
residual = s5-1+xi5
print('min margin feasibility  =', residual.min())
print('min gamma              =', gamma5.min())
print('max |lambda*residual|  =', np.max(np.abs(alpha5*residual)))
print('max |gamma*xi|         =', np.max(np.abs(gamma5*xi5)))
print('||w - sum alpha*y*x||  =', np.linalg.norm(w5 - ((alpha5*y5)[:,None]*X5).sum(axis=0)))
print('|sum alpha*y|          =', np.abs(alpha5@y5))
assert residual.min() > -1e-5
assert np.max(np.abs(alpha5*residual)) < 1e-4
assert np.max(np.abs(gamma5*xi5)) < 1e-4


# %% Notebook cell 16
tol = 1e-6
for k,(a,s,z) in enumerate(zip(alpha5,s5,xi5),start=1):
    case = 'lambda=0' if a<tol else ('0<lambda<C' if a<C5-tol else 'lambda=C')
    print(f'point {k}: {case:12s}  signed margin={s:6.3f}, slack={z:6.3f}')
free = np.where((alpha5>tol) & (alpha5<C5-tol))[0]
if len(free):
    candidate_biases = y5[free] - X5[free]@w5
    print('自由サポートベクトルから復元したバイアス：',candidate_biases,
          '平均=',candidate_biases.mean())
else:
    print('0<lambda<C の点なし → この単純公式は使えず、KKT境界の検討が必要')


# %% Notebook cell 18
Xraw, yraw = make_moons(n_samples=400, noise=0.28, random_state=21)
# データを傾けて、非線形な分布を保ちつつ視覚的に教科書と類似した構成にする
X = Xraw @ np.array([[1.2, 0.25],[-0.3, 1.4]])
y = 2*yraw-1
print('データ数=',len(y),'クラスごと=',np.bincount(yraw))
plt.figure(figsize=(6,4))
plt.scatter(X[:,0],X[:,1],c=y,s=20,edgecolors='k',linewidths=.2)
plt.xlabel('x1');plt.ylabel('x2');plt.title('Synthetic two-moons dataset');plt.show()


# %% Notebook cell 19
def fit_and_describe(X,y,C):
    model=SVC(kernel='linear', C=C, tol=1e-8, max_iter=500000).fit(X,y)
    w=model.coef_[0]; bias=model.intercept_[0]
    signed=y*model.decision_function(X)
    xi=np.maximum(0,1-signed)
    alpha=np.zeros(len(y));alpha[model.support_]=np.abs(model.dual_coef_[0])
    n_sv=np.count_nonzero(alpha>1e-6)
    n_error=np.count_nonzero(signed<0)
    n_violation=np.count_nonzero(xi>1e-6)
    margin=2/np.linalg.norm(w)
    print(f'C={C:6.2f}, SV={n_sv:3d}, violations={n_violation:3d}, errors={n_error:3d}, margin width={margin:.4f}')
    return model,w,bias,signed,xi,alpha

runs={C:fit_and_describe(X,y,C) for C in [0.1,10.0]}
fig, axs=plt.subplots(1,2,figsize=(12,4.8))
xx, yy=np.meshgrid(np.linspace(X[:,0].min()-.5,X[:,0].max()+.5,250),
                   np.linspace(X[:,1].min()-.5,X[:,1].max()+.5,250))
pts=np.c_[xx.ravel(), yy.ravel()]
for ax,(C,(model,w,bias,signed,xi,alpha)) in zip(axs,runs.items()):
    Z=model.decision_function(pts).reshape(xx.shape)
    ax.contourf(xx,yy,Z>0,alpha=.12)
    ax.contour(xx,yy,Z,levels=[-1,0,1],linestyles=['--','-','--'],linewidths=[1,2,1])
    ax.scatter(X[:,0],X[:,1],c=y,s=16,edgecolors='k',linewidths=.1)
    ax.scatter(model.support_vectors_[:,0],model.support_vectors_[:,1],
               s=65,facecolors='none',edgecolors='black',linewidths=1)
    ax.set_title(f'C={C}; SV={len(model.support_)}; margin={2/np.linalg.norm(w):.3f}')
    ax.set_xlabel('x1');ax.set_ylabel('x2')
plt.tight_layout();plt.show()


# %% Notebook cell 22
Xp = np.array([[-2.],[2.]])
yp = np.array([-1.,1.])
Hp = (yp[:,None]*yp[None,:])*(Xp@Xp.T)
print('H=\n',Hp)
for C in [0.05,0.2,1.0]:
    tstar=min(C,1/8)
    t=np.linspace(0,C,250)
    D=2*t-8*t*t
    print(f'C={C}, t*={tstar:.5f}, D(t*)={2*tstar-8*tstar**2:.5f}')
    plt.plot(t,D,label=f'C={C}')
    plt.scatter([tstar],[2*tstar-8*tstar**2])
plt.xlabel('t = lambda1 = lambda2');plt.ylabel('D(t)')
plt.title('Two-variable SMO subproblem');plt.legend();plt.grid(alpha=.25);plt.show()


# %% Notebook cell 24
def solve_primal_qp(X,y,C):
    n,d=X.shape
    # z=[w(0:d),bias(d),xi(d+1:)]
    def obj(z):return 0.5*z[:d]@z[:d]+C*z[d+1:].sum()
    def grad(z):return np.r_[z[:d],0.,np.full(n,C)]
    # signed margin - 1 + xi >= 0
    A=np.zeros((n,d+1+n))
    A[:,:d]=y[:,None]*X
    A[:,d]=y
    A[:,d+1:]=np.eye(n)
    return minimize(obj,np.r_[np.zeros(d+1),np.ones(n)],jac=grad,method='SLSQP',
        bounds=[(None,None)]*(d+1)+[(0,None)]*n,
        constraints=[{'type':'ineq','fun':lambda z:A@z-np.ones(n),'jac':lambda z:A}],
        options={'ftol':1e-12,'maxiter':3000})
pr=solve_primal_qp(X5,y5,C5)
if not pr.success: raise RuntimeError(pr.message)
dual_value=alpha_qp.sum()-.5*alpha_qp@H5@alpha_qp
print('primal solution [w, bias, xi...] =',pr.x)
print('primal value =',pr.fun)
print('dual value   =',dual_value)
print('duality gap =',pr.fun-dual_value)
assert abs(pr.fun-dual_value)<1e-6
