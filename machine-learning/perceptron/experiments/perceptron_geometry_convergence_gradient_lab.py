# -*- coding: utf-8 -*-
"""perceptron_geometry_convergence_gradient_lab

初回移行元: machine-learning/perceptron/notebooks/perceptron_geometry_convergence_gradient_lab.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'perceptron_geometry_convergence_gradient_lab')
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



# %% Notebook cell 2
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)
plt.rcParams['font.size'] = 11
rng = np.random.default_rng(42)
print('NumPy:', np.__version__)
print('実験準備完了')


# %% Notebook cell 4
w = np.array([3.0, 4.0])
w0 = -10.0
xk = np.array([4.0, 2.0])
x0 = np.array([10.0/3.0, 0.0])  # 境界上の任意の点
g = lambda x: w0 + np.dot(w, x)
foot = xk - g(xk) * w / np.dot(w, w)
formula_distance = abs(g(xk)) / np.linalg.norm(w)
projection_distance = abs(np.dot(w/np.linalg.norm(w), xk-x0))
actual_distance = np.linalg.norm(xk-foot)
print('g(xk) =', g(xk), '  ||w|| =', np.linalg.norm(w))
print('垂線の足 h =', foot, '  g(h) =', g(foot))
print('公式による距離 =', formula_distance)
print('射影による距離 =', projection_distance)
print('垂線の足までの距離 =', actual_distance)
assert np.allclose([formula_distance, projection_distance, actual_distance], 2)

fig, ax = plt.subplots(figsize=(7, 5))
xx = np.linspace(-1, 6, 250)
ax.plot(xx, (10-3*xx)/4, label='Decision boundary: 3x + 4y - 10 = 0', lw=2)
ax.scatter(*xk, s=75, label='Sample xk')
ax.scatter(*foot, s=70, label='Perpendicular foot h')
ax.scatter(*x0, s=55, marker='x', label='Arbitrary boundary point x0')
ax.plot([xk[0],foot[0]],[xk[1],foot[1]],'--',lw=2,label=f'Shortest distance = {actual_distance:.2f}')
ax.plot([x0[0],xk[0]],[x0[1],xk[1]],':',lw=1.5,label='Vector xk-x0')
ax.arrow(foot[0], foot[1], .5*w[0]/np.linalg.norm(w), .5*w[1]/np.linalg.norm(w), head_width=.1, length_includes_head=True)
ax.set(xlabel='Feature 1',ylabel='Feature 2',title='Experiment 1: Distance = length of normal projection',xlim=(-1,6),ylim=(-1,5))
ax.set_aspect('equal',adjustable='box'); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.show()


# %% Notebook cell 6
for scale in [0.1, 1, 7]:
    w2, w02 = scale*w, scale*w0
    d = abs(w02 + w2@xk) / np.linalg.norm(w2)
    print(f'scale={scale:>4}: g(xk)={w02+w2@xk:>6.2f}, distance={d:.4f}')


# %% Notebook cell 8
x = np.array([2., 1.])
b = +1
w_before = np.array([-1., 0.])  # 正クラスなのにスコア -2
rho = 0.5
unit = x/np.linalg.norm(x)
perp = np.array([-unit[1],unit[0]])
update_directions = {'aligned': unit, '45-deg-ish': (unit+perp)/np.sqrt(2),
                     'orthogonal': perp, 'opposite': -unit}
print('初期スコア b(w·x) =', b*(w_before@x))
for name,v in update_directions.items():
    after = w_before + rho*b*v
    improvement = b*(after@x)-b*(w_before@x)
    print(f'{name:>12}  inner_product={v@x:+.4f}  improvement={improvement:+.4f}')
    assert np.isclose(improvement, rho*(v@x))

angles = np.linspace(-np.pi, np.pi, 300)
cosines = rho*np.linalg.norm(x)*np.cos(angles)
fig,ax=plt.subplots(figsize=(7,3.5))
ax.plot(np.rad2deg(angles),cosines)
ax.axhline(0,color='gray',lw=1)
ax.set(xlabel='Angle between v and x (degrees)', ylabel='Correct-label score improvement',
       title='Same update norm: improvement is proportional to cos(angle)')
ax.grid(alpha=.3);plt.show()


# %% Notebook cell 11
x = np.array([2., 1.]); b = 1.; w = np.array([-1., 0.])
loss = lambda ww: max(0.0, -b*(ww@x))
analytical_grad = -b*x
h=1e-6
finite_grad = np.array([(loss(w+h*np.eye(2)[i])-loss(w-h*np.eye(2)[i]))/(2*h) for i in range(2)])
print('損失 L(w) =', loss(w))
print('解析的勾配 =', analytical_grad, '数値的勾配 =', finite_grad)
assert np.allclose(finite_grad,analytical_grad,atol=1e-7)
for learning_rate in [0.05,0.2,0.5,1.0]:
    updated = w - learning_rate*analytical_grad
    print(f'rho={learning_rate:4.2f}: L(before)={loss(w):.2f}, L(after)={loss(updated):.2f}, signed score={b*(updated@x):+.2f}')

rhos=np.linspace(0,1,150)
fig,ax=plt.subplots(figsize=(6.5,3.5))
ax.plot(rhos,[loss(w-t*analytical_grad) for t in rhos])
ax.set(xlabel='Learning rate rho',ylabel='Perceptron loss after one update',title='Loss decreases along negative gradient (for this single example)')
ax.grid(alpha=.3);plt.show()


# %% Notebook cell 13
X = np.array([[2.,0.],[0.,2.],[-1.,1.],[-2.,-1.],[1.,-2.]])
y = np.array([1,1,-1,-1,-1])

def train_perceptron(X, y, rho=1.0, epochs=100, initial=None):
    w = np.zeros(X.shape[1]) if initial is None else np.array(initial,dtype=float).copy()
    history=[]; updates=0; converged=False
    for epoch in range(1,epochs+1):
        mistakes=0
        for i,(xi,bi) in enumerate(zip(X,y),start=1):
            before=w.copy(); score=float(w@xi); margin=float(bi*score)
            update=margin<=0
            if update:
                w += rho*bi*xi; updates+=1; mistakes+=1
            history.append(dict(epoch=epoch,index=i,score=score,margin=margin,update=update,
                                before=before,after=w.copy()))
        if mistakes==0:
            converged=True;break
    return w,history,updates,converged

w_final,history,updates,converged=train_perceptron(X,y)
print('最後の重み w =',w_final,'更新回数 =',updates,'収束 =',converged,'検査したエポック =',max(h['epoch'] for h in history))
print('\nepoch | point | b*g(x) before | update? | w before -> w after')
for h in history:
    print(f"{h['epoch']:>5} | {h['index']:>5} | {h['margin']:>13.1f} | {'YES' if h['update'] else ' no':>7} | {h['before']} -> {h['after']}")
assert np.allclose(w_final,[3,2]) and updates==5 and converged
assert np.all(y*(X@w_final)>0)


# %% Notebook cell 15
updates_list=[h for h in history if h['update']]
fig,axes=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey=True)
stages=[np.zeros(2)]+[h['after'] for h in updates_list]
xx=np.linspace(-3,3,200)
for index,(ax,ww) in enumerate(zip(axes.flat,stages)):
    ax.scatter(X[y==1,0],X[y==1,1],c='tab:blue',s=60,label='+1')
    ax.scatter(X[y==-1,0],X[y==-1,1],c='tab:orange',s=60,marker='s',label='-1')
    if np.linalg.norm(ww)>0:
        if abs(ww[1])>1e-10: ax.plot(xx,-ww[0]/ww[1]*xx,'k--',lw=1.5)
        else: ax.axvline(0,color='k',ls='--')
        ax.arrow(0,0,ww[0]*.18,ww[1]*.18,head_width=.10,color='tab:green',length_includes_head=True)
    ax.set(title=f'Step {index}: w={ww.astype(int)}',xlim=(-3,3),ylim=(-3,3))
    ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5);ax.grid(alpha=.2)
axes[0,0].legend(loc='upper right',fontsize=8)
fig.suptitle('Perceptron decision boundary after each update',fontsize=14)
plt.tight_layout();plt.show()


# %% Notebook cell 17
# 実際に見つかった分離方向 w_final / ||w_final|| は、定理の u の候補になる。
u = w_final/np.linalg.norm(w_final)
signed_projections = y*(X@u)
gamma = float(signed_projections.min())
R=float(np.linalg.norm(X,axis=1).max())
bound=(R/gamma)**2
print('単位分離方向 u =',u)
print('各点の幾何学的な符号付きマージン =',signed_projections)
print('gamma =',gamma,'R =',R)
print('定理の更新上界 (R/gamma)^2 =',bound)
print('実際の更新回数 M =',updates)
assert gamma>0 and updates<=bound+1e-10

# 各「更新直後」の進行をプロット
ws=[np.zeros(2)]+[h['after'] for h in updates_list]
progress=np.array([ww@u for ww in ws])
norms=np.array([np.linalg.norm(ww) for ww in ws])
ms=np.arange(len(ws))
fig,ax=plt.subplots(figsize=(7,4))
ax.plot(ms,progress,'o-',label='w_m · u (actual)')
ax.plot(ms,ms*gamma,'--',label='m * gamma (lower bound)')
ax.plot(ms,R*np.sqrt(ms),':',label='R sqrt(m) (norm upper bound)')
ax.plot(ms,norms,'s-',alpha=.7,label='||w_m|| (actual)')
ax.set(xlabel='Number of updates m',ylabel='Magnitude',title='Convergence theorem: progress vs. growth')
ax.grid(alpha=.3);ax.legend(fontsize=9);plt.show()
assert np.all(progress+1e-9>=ms*gamma)
assert np.all(norms<=R*np.sqrt(ms)+1e-9)


# %% Notebook cell 20
base=None
for rho in [0.1,0.5,1.,3.,10.]:
    ww,hh,mm,cc=train_perceptron(X,y,rho=rho)
    print(f'rho={rho:>4}: w={ww}, updates={mm}, converged={cc}, same classifier={np.all(y*(X@ww)>0)}')
    assert np.allclose(ww/rho,w_final) and mm==updates


# %% Notebook cell 22
X_bad = np.array([[1.,1.],[1.,1.]])
y_bad = np.array([+1,-1])
w_bad,h_bad,m_bad,c_bad=train_perceptron(X_bad,y_bad,rho=1.,epochs=12)
print('converged =',c_bad,'updates =',m_bad,'epochs =',max(h['epoch'] for h in h_bad))
print('last w =',w_bad)
print('更新後の重み（先頭8回）:',[h['after'].tolist() for h in h_bad if h['update']][:8])
assert not c_bad

fig,ax=plt.subplots(figsize=(6.5,3))
ax.step(range(1,len(h_bad)+1),np.cumsum([h['update'] for h in h_bad]),where='post')
ax.set(xlabel='Patterns checked',ylabel='Cumulative updates',title='Nonseparable data: updates continue (capped experiment)')
ax.grid(alpha=.3);plt.show()


# %% Notebook cell 24
G=X@X.T
alpha=np.zeros(len(X),dtype=int)
w=np.zeros(2)
dual_updates=[]
for epoch in range(1,101):
    epoch_updates=0
    for j in range(len(X)):
        score_dual=G[j]@(alpha*y)
        score_primal=w@X[j]
        assert np.isclose(score_dual,score_primal)
        if y[j]*score_dual<=0:
            alpha[j]+=1
            w+=y[j]*X[j]
            dual_updates.append((epoch,j+1,alpha.copy(),w.copy()))
            epoch_updates+=1
    if epoch_updates==0:break
print('Gram matrix:\n',G)
print('alpha =',alpha)
print('w from alpha =',(alpha*y)@X)
print('w from primal =',w)
print('updates =',len(dual_updates))
assert np.array_equal(alpha,[1,1,2,0,1])
assert np.allclose(w,w_final)
