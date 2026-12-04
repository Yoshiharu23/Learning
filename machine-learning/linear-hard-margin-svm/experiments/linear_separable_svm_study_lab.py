# -*- coding: utf-8 -*-
"""linear_separable_svm_study_lab

初回移行元: machine-learning/linear-hard-margin-svm/notebooks/linear_separable_svm_study_lab.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'linear_separable_svm_study_lab')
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

np.set_printoptions(precision=6, suppress=True)
plt.rcParams["figure.figsize"] = (7.5, 5.5)
plt.rcParams["axes.grid"] = True
rng = np.random.default_rng(42)
print("Ready: NumPy / SciPy / Matplotlib / scikit-learn")


# %% Notebook cell 6
X1 = np.array([[-2.0], [2.0], [4.0]])
y1 = np.array([-1., +1., +1.])
w1 = np.array([0.5])
bias1 = 0.
functional_margins = y1 * (X1 @ w1 + bias1)
signed_distances = functional_margins / np.linalg.norm(w1)
print("functional margins:", functional_margins)
print("signed distances:", signed_distances)
print("full margin width R:", 2/np.linalg.norm(w1))
assert np.all(functional_margins >= 1 - 1e-12)
fig, ax = plt.subplots(figsize=(8,2.7))
ax.axvline(0, color="black", lw=2, label="decision boundary")
ax.axvline(-2, color="tab:green", linestyle="--", label="margin planes")
ax.axvline(+2, color="tab:green", linestyle="--")
ax.scatter(X1[:,0], np.zeros(3), c=["tab:orange","tab:blue","tab:blue"], s=95, zorder=3)
for i, x in enumerate(X1[:,0]):
    ax.annotate(f"x{i+1}={x:g}", (x,0), xytext=(0,12), textcoords="offset points", ha="center")
ax.set_xlim(-5,6); ax.set_ylim(-.5,.7); ax.set_yticks([])
ax.set_xlabel("x"); ax.legend(loc="upper left")
plt.show()


# %% Notebook cell 10
G1 = X1 @ X1.T
H1 = (y1[:,None] * y1[None,:]) * G1
print("G =\n", G1)
print("H =\n", H1)
print("eigenvalues(H) =", np.linalg.eigvalsh(H1))
assert np.linalg.eigvalsh(H1).min() > -1e-10
lambda1 = np.array([1/8, 1/8, 0.])
print("dual feasibility lambda>=0:", (lambda1 >= 0).all())
print("equality lambda^T b:", lambda1 @ y1)
print("dual objective:", lambda1.sum() - .5*lambda1@H1@lambda1)
print("primal objective:", .5*w1@w1)
assert abs(lambda1.sum()-.5*lambda1@H1@lambda1 - .5*w1@w1) < 1e-10


# %% Notebook cell 12
Xpos = np.array([[2.5,1.0],[3.0,2.0],[3.5,0.0],[2.0,2.5],[4.0,1.5]])
Xneg = np.array([[-2.0,-1.0],[-3.0,0.0],[-2.5,-2.0],[-3.0,-2.5],[-1.8,-0.2]])
X = np.vstack([Xpos, Xneg])
y = np.r_[np.ones(len(Xpos)), -np.ones(len(Xneg))]
n, d = X.shape
fig, ax = plt.subplots()
ax.scatter(X[y==1,0], X[y==1,1], label="class +1", s=75)
ax.scatter(X[y==-1,0], X[y==-1,1], label="class -1", marker="^", s=85)
for i, xy in enumerate(X): ax.annotate(str(i+1), xy, xytext=(5,5), textcoords="offset points")
ax.set_xlabel("feature 1"); ax.set_ylabel("feature 2"); ax.axis("equal"); ax.legend()
plt.show()
print("n =", n, "d =", d)


# %% Notebook cell 13
G = X @ X.T
H = (y[:,None]*y[None,:])*G

def dual_value(lam):
    return np.sum(lam) - 0.5*lam @ H @ lam

def neg_dual(lam):
    return -dual_value(lam)

def neg_dual_grad(lam):
    return H @ lam - np.ones(n)

constraints = [{"type":"eq", "fun":lambda lam: float(lam@y), "jac":lambda lam:y}]
result = minimize(neg_dual, np.zeros(n), jac=neg_dual_grad,
                  bounds=[(0,None)]*n, constraints=constraints,
                  method="SLSQP", options={"ftol":1e-12, "maxiter":5000})
assert result.success, result.message
lam = np.maximum(result.x, 0)
print("optimization:", result.message)
print("lambda* =", lam)
print("sum(lambda * label) =", lam @ y)
print("H eigenvalues (min/max) =", np.linalg.eigvalsh(H)[[0,-1]])
print("dual optimum =", dual_value(lam))


# %% Notebook cell 15
eps = 1e-6
support_mask = lam > eps
w = (lam*y) @ X
sv_indices = np.flatnonzero(support_mask)
bias_candidates = y[support_mask] - X[support_mask]@w
bias = np.mean(bias_candidates)
functional = y*(X@w+bias)
slack_to_margin = functional-1
print("support indices (1-based):", sv_indices+1)
print("w* =", w, "w0* =", bias)
print("bias candidates =", bias_candidates)
print("functional margin b*g(x) =", functional)
print("full margin R =", 2/np.linalg.norm(w))
assert functional.min() >= 1-1e-5, "Primal feasibility issue"
assert np.max(np.abs(bias_candidates-bias)) < 1e-4, "Bias estimate inconsistency"


# %% Notebook cell 17
def plot_linear_svm(X, y, w, bias, support_mask=None, title="Linear hard-margin SVM"):
    fig, ax = plt.subplots(figsize=(8,6))
    ax.scatter(X[y==1,0], X[y==1,1], s=75, label="class +1")
    ax.scatter(X[y==-1,0], X[y==-1,1], s=85, marker="^", label="class -1")
    if support_mask is not None:
        ax.scatter(X[support_mask,0], X[support_mask,1], s=185,
                   facecolors="none", edgecolors="black", linewidths=2,
                   label="support vectors")
    x0, x1 = X[:,0].min()-1, X[:,0].max()+1
    y0, y1_ = X[:,1].min()-1.5, X[:,1].max()+1.5
    xx, yy = np.meshgrid(np.linspace(x0,x1,320),np.linspace(y0,y1_,320))
    zz = w[0]*xx + w[1]*yy + bias
    cs = ax.contour(xx,yy,zz,levels=[-1,0,1],colors=["green","black","green"],
                    linestyles=["--","-","--"],linewidths=[1.7,2.5,1.7])
    ax.clabel(cs,fmt={-1:"g=-1",0:"g=0",1:"g=1"})
    ax.set(xlim=(x0,x1),ylim=(y0,y1_),xlabel="feature 1",ylabel="feature 2",title=title)
    ax.set_aspect("equal", adjustable="box"); ax.legend()
    plt.show()
plot_linear_svm(X,y,w,bias,support_mask)


# %% Notebook cell 19
stationarity_w = np.linalg.norm(w - (lam*y)@X)
stationarity_b = abs(lam@y)
min_primal_slack = np.min(slack_to_margin)
min_lambda = np.min(lam)
complementary = lam*slack_to_margin
primal_obj = 0.5*w@w
dual_obj = dual_value(lam)
checks = {
    "stationarity w": stationarity_w,
    "stationarity bias": stationarity_b,
    "min primal slack": min_primal_slack,
    "min lambda": min_lambda,
    "max |complementarity|": np.max(np.abs(complementary)),
    "duality gap": primal_obj-dual_obj,
}
for k,v in checks.items(): print(f"{k:27s}: {v:+.9e}")
assert stationarity_w < 1e-7
assert stationarity_b < 1e-5
assert min_primal_slack > -1e-5
assert min_lambda >= -1e-12
assert np.max(np.abs(complementary)) < 1e-5
assert abs(primal_obj-dual_obj) < 1e-5
print("KKT checks passed (numerical tolerance 1e-5)")


# %% Notebook cell 21
print(" idx | label | lambda | b*g(x) | b*g(x)-1 | lambda*(b*g-1)")
for i in range(n):
    print(f" {i+1:3d} | {int(y[i]):+d}     | {lam[i]:7.5f} | {functional[i]:7.5f} | "
          f"{slack_to_margin[i]:+10.6f} | {complementary[i]:+.3e}")
fig, ax = plt.subplots(figsize=(7,4))
ax.scatter(slack_to_margin,lam,s=85)
for i in range(n): ax.annotate(str(i+1),(slack_to_margin[i],lam[i]),xytext=(4,4),textcoords="offset points")
ax.set(xlabel="b_k*g(x_k) - 1  (constraint slack)",ylabel="lambda_k",title="KKT complementary slackness")
plt.show()


# %% Notebook cell 23
clf = SVC(kernel="linear", C=1e5, tol=1e-9)
clf.fit(X,y)
print("our w:", w, "sklearn w:",clf.coef_[0])
print("our bias:",bias,"sklearn bias:",clf.intercept_[0])
print("training prediction matches:", np.array_equal(np.sign(X@w+bias),clf.predict(X)))
assert np.allclose(w,clf.coef_[0],atol=1e-3)
assert abs(bias-clf.intercept_[0])<1e-3


# %% Notebook cell 25
wp=np.zeros(d); bp=0.; mistakes=0
for epoch in range(1000):
    epoch_updates=0
    for i in range(n):
        if y[i]*(X[i]@wp+bp)<=0:
            wp += y[i]*X[i]
            bp += y[i]
            mistakes+=1; epoch_updates+=1
    if epoch_updates==0: break
assert epoch_updates==0
perceptron_geom = np.min(y*(X@wp+bp))/np.linalg.norm(wp)
svm_geom = 1/np.linalg.norm(w)
print("perceptron updates:",mistakes,"epochs checked:",epoch+1)
print("perceptron minimum geometric margin:",perceptron_geom)
print("SVM minimum geometric margin:",svm_geom)
print("SVM margin >= perceptron margin:",svm_geom+1e-6>=perceptron_geom)
plot_linear_svm(X,y,wp,bp,title="Perceptron: a separating hyperplane")
plot_linear_svm(X,y,w,bias,support_mask,title="SVM: maximum-margin hyperplane")


# %% Notebook cell 27
# 練習: 2次元データの1点を動かし、最初から再実行して結果を比較しよう
# 例（コメントを外して変更したら、実験2以降のセルを再実行）:
# Xpos[0] = [1.5, 1.0]
# X = np.vstack([Xpos, Xneg])
# ※ クラスが線形分離可能なままか確認すること
print("Current full margin R =",2/np.linalg.norm(w))
print("Current support vector count =",support_mask.sum())
