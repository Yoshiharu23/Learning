# -*- coding: utf-8 -*-
"""potential_function_dual_perceptron

初回移行元: machine-learning/potential-function-dual-perceptron/notebooks/potential_function_dual_perceptron.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'potential_function_dual_perceptron')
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

np.set_printoptions(precision=3, suppress=True)
plt.rcParams['figure.figsize'] = (7, 5)
plt.rcParams['axes.grid'] = True
rng = np.random.default_rng(42)


# %% Notebook cell 4
# 教科書 p.27 式(2.8)〜(2.11) の値をそのまま使用
mu11 = np.array([-2.0,  1.7])
Sigma11 = np.array([[0.659,  0.453],
                    [0.453,  0.399]])

mu21 = np.array([ 0.6,  1.2])
Sigma21 = np.array([[ 0.197, -0.185],
                    [-0.185,  0.638]])

mu12 = np.array([ 1.2, -2.2])
Sigma12 = np.array([[1.236, 0.360],
                    [0.360, 0.168]])

mu22 = np.array([-1.7, -1.6])
Sigma22 = np.array([[ 0.242, -0.045],
                    [-0.045,  0.398]])

components = [
    ('omega1-1', mu11, Sigma11, +1),
    ('omega1-2', mu21, Sigma21, +1),
    ('omega2-1', mu12, Sigma12, -1),
    ('omega2-2', mu22, Sigma22, -1),
]

n_per_component = 65  # 各成分の標本数。4成分で合計260点
seed = 42
rng = np.random.default_rng(seed)

parts, labels = [], []
for name, mu, cov, label in components:
    assert np.allclose(cov, cov.T), name + ': not symmetric'
    assert np.linalg.eigvalsh(cov).min() > 0, name + ': not positive definite'
    Xi = rng.multivariate_normal(mu, cov, size=n_per_component)
    parts.append(Xi)
    labels.append(np.full(n_per_component, label, dtype=int))

X = np.vstack(parts)
y = np.concatenate(labels)
X1, X2 = X[y == 1], X[y == -1]
print('X shape:', X.shape, 'class counts:', np.unique(y, return_counts=True))
for name, mu, cov, label in components:
    print(f'{name}: mean={mu}, covariance=\n{cov}\n')

# データ分布：元の教科書の例に近い曲線状の配置
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X1[:, 0], X1[:, 1], s=28, facecolors='none', edgecolors='tab:blue', label=r'$\omega_1$')
ax.scatter(X2[:, 0], X2[:, 1], s=28, marker='^', facecolors='none', edgecolors='tab:orange', label=r'$\omega_2$')
for name, mu, cov, label in components:
    ax.scatter(*mu, marker='x', s=90, linewidths=2, color='tab:blue' if label == 1 else 'tab:orange')
ax.set(xlim=(-5, 5), ylim=(-5, 5), xlabel='$x_1$', ylabel='$x_2$',
       title='Textbook Gaussian mixture samples (p.27)')
ax.set_aspect('equal', adjustable='box')
ax.legend()
plt.show()


# %% Notebook cell 6
def gaussian_potential(A, B, sigma):
    """A:(m,d), B:(n,d) -> K:(m,n) with K_ij=exp(-||A_i-B_j||^2/(2*sigma^2))."""
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    if sigma <= 0:
        raise ValueError('sigma must be positive')
    d2 = np.sum((A[:, None, :] - B[None, :, :])**2, axis=2)
    return np.exp(-d2 / (2 * sigma**2))

sigma = 2.0  # 教科書4.4節の設定
G = gaussian_potential(X, X, sigma)
print('Gram matrix shape:', G.shape, '; diagonal:', G.diagonal()[:4])
plt.imshow(G, interpolation='nearest', cmap='viridis', aspect='auto')
plt.colorbar(label='K(x_i, x_j)')
plt.title('Gaussian potential Gram matrix')
plt.show()


# %% Notebook cell 8
class PotentialDualPerceptron:
    def __init__(self, sigma=1.2, max_epochs=600):
        self.sigma = sigma
        self.max_epochs = max_epochs

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float).copy()
        self.y_train_ = np.asarray(y, dtype=int).copy()
        if set(np.unique(self.y_train_)) - {-1, 1}:
            raise ValueError('labels must be -1 or +1')
        n = len(self.y_train_)
        self.alpha_ = np.zeros(n, dtype=int)
        gram = gaussian_potential(self.X_train_, self.X_train_, self.sigma)
        self.history_ = []
        self.snapshots_ = {0: self.alpha_.copy()}
        self.total_updates_ = 0
        self.converged_ = False

        for epoch in range(1, self.max_epochs + 1):
            updates = 0
            for k in range(n):
                # 現時点の学習済み係数で x_k を判定
                score = gram[k] @ (self.alpha_ * self.y_train_)
                if self.y_train_[k] * score <= 0:
                    self.alpha_[k] += 1  # 教科書式 (4.12)
                    updates += 1
            self.total_updates_ += updates
            scores = gram @ (self.alpha_ * self.y_train_)
            mistakes = int(np.count_nonzero(self.y_train_ * scores <= 0))
            self.history_.append((epoch, updates, mistakes, np.count_nonzero(self.alpha_)))
            if epoch in (1, 5, 20, 50, 100, self.max_epochs):
                self.snapshots_[epoch] = self.alpha_.copy()
            if mistakes == 0:
                self.converged_ = True
                self.snapshots_[epoch] = self.alpha_.copy()
                break
        self.n_epochs_ = epoch
        return self

    def decision_function(self, X_new, alpha=None):
        X_new = np.atleast_2d(np.asarray(X_new, dtype=float))
        if alpha is None:
            alpha = self.alpha_
        # 非ゼロ係数の点のみ計算する：寄与ベクトル
        active = np.flatnonzero(alpha)
        if active.size == 0:
            return np.zeros(len(X_new))
        K = gaussian_potential(X_new, self.X_train_[active], self.sigma)
        return K @ (alpha[active] * self.y_train_[active])

    def predict(self, X_new):
        return np.where(self.decision_function(X_new) >= 0, 1, -1)

model = PotentialDualPerceptron(sigma=sigma, max_epochs=600).fit(X, y)
print(f'epochs: {model.n_epochs_}; converged: {model.converged_}')
print(f'total updates: {model.total_updates_}')
print(f'nonzero alpha (contributors): {np.count_nonzero(model.alpha_)} / {len(model.alpha_)}')
print(f'training accuracy: {(model.predict(X) == y).mean():.3f}')
print('first 20 alpha:', model.alpha_[:20])


# %% Notebook cell 10
hist = np.array(model.history_)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist[:, 0], hist[:, 1], label='updates / epoch')
axes[0].plot(hist[:, 0], hist[:, 2], label='remaining errors after epoch')
axes[0].set(xlabel='epoch', ylabel='count', title='Learning history')
axes[0].legend()
axes[1].stem(np.arange(len(X)), model.alpha_, basefmt=' ')
axes[1].set(xlabel='training sample index', ylabel=r'$\alpha_k$', title='Learned dual coefficients')
plt.tight_layout()
plt.show()

# αが0より大きい（更新された）要素のインデックスを取得
active_indices = np.flatnonzero(model.alpha_)

print("インデックス : αの値")
for idx in active_indices:
    print(f"{idx} : {model.alpha_[idx]}")


# %% Notebook cell 12
def plot_boundary(model, X, y, ax=None, alpha=None, title=''):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    if alpha is None:
        alpha = model.alpha_
    pad = 1.3
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min()-pad, X[:, 0].max()+pad, 180),
                         np.linspace(X[:, 1].min()-pad, X[:, 1].max()+pad, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = model.decision_function(grid, alpha=alpha).reshape(xx.shape)
    ax.contourf(xx, yy, scores, levels=[-1e10, 0, 1e10], colors=['#ffe4c7','#dceafa'], alpha=.5)
    if scores.min() < 0 < scores.max():
        ax.contour(xx, yy, scores, levels=[0], colors='black', linewidths=2)
    ax.scatter(X[y==1, 0], X[y==1, 1], facecolors='none', edgecolors='tab:blue', s=34, label='+1')
    ax.scatter(X[y==-1, 0], X[y==-1, 1], marker='^', c='tab:orange', s=34, label='-1')
    active = alpha>0
    if np.any(active):
        ax.scatter(X[active, 0], X[active, 1], s=110, facecolors='none', edgecolors='black', linewidths=1.5, label=r'$\alpha_k>0$')
    ax.set(xlabel='$x_1$', ylabel='$x_2$', title=title)
    return ax

fig, ax = plt.subplots(figsize=(7, 6))
plot_boundary(model, X, y, ax, title='Gaussian potential + dual perceptron')
ax.legend(loc='best')
plt.show()


# %% Notebook cell 14
snap_items = list(model.snapshots_.items())
# 初期状態・途中・最終状態を選択
selected = [snap_items[0]]
if len(snap_items) > 2:
    selected += [snap_items[len(snap_items)//2]]
selected += [snap_items[-1]]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (ep, alpha) in zip(axes, selected):
    plot_boundary(model, X, y, ax, alpha=alpha, title=f'epoch {ep} / contributors {(alpha>0).sum()}')
plt.tight_layout()
plt.show()


# %% Notebook cell 16
x_new = np.array([[0.0, 0.0], [1.5, -0.5], [-1.5, 0.6]])
active = np.flatnonzero(model.alpha_)
for x_new_i in x_new:
    Kvals = gaussian_potential(x_new_i[None, :], X[active], model.sigma)[0]
    contributions = model.alpha_[active] * y[active] * Kvals
    score = contributions.sum()
    print(f'x={x_new_i}, g(x)={score:+.4f}, predicted={1 if score>=0 else -1}, contributions={len(active)}')
    assert np.allclose(score, model.decision_function(x_new_i)[0])


# %% Notebook cell 18
sigmas = [0.2, 1.0, 2.0, 4.0]
fig, axes = plt.subplots(1, 4, figsize=(19, 4))
summary = []
for ax, s in zip(axes, sigmas):
    m = PotentialDualPerceptron(sigma=s, max_epochs=250).fit(X, y)
    accuracy = (m.predict(X) == y).mean()
    summary.append((s, m.n_epochs_, m.converged_, np.count_nonzero(m.alpha_), round(float(accuracy),3)))
    plot_boundary(m, X, y, ax, title=f'sigma={s}, accuracy={accuracy:.2f}')
plt.tight_layout()
plt.show()
print('sigma | epochs | converged | contributors | train accuracy')
for row in summary: print(*row, sep=' | ')
