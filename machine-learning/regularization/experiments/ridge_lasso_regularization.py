# -*- coding: utf-8 -*-
"""ridge_lasso_regularization

初回移行元: machine-learning/regularization/notebooks/ridge_lasso_regularization.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'ridge_lasso_regularization')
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
#使うライブラリをまとめて読み込む
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Notebook-only: %matplotlib inline

#環境にある日本語フォントを選ぶ（OSのパッケージは自動インストールしない）
from matplotlib import font_manager
font_candidates = ['Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', 'IPAPGothic',
                   'IPAGothic', 'Hiragino Sans', 'Yu Gothic', 'Meiryo']
installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = [name for name in font_candidates if name in installed_fonts] + ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

#グラフの見た目をそろえる
plt.rcParams['figure.figsize'] = (7.2, 4.4)
plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.25

#色設定
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
MAGENTA, GREEN, VIOLET, RED = '#e87ba4', '#008300', '#4a3aa7', '#e34948'
PAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=PAL)

#乱数。教科書の randn(n) と同じ書き方ができるようにしておく
rng = np.random.default_rng(2026)
def randn(*shape):
    return rng.standard_normal(shape)


# %% Notebook cell 4
#元Notebookと同じBoston住宅価格CSV。データの版をコミットで固定する。
import os
DATA_URL = 'https://raw.githubusercontent.com/selva86/datasets/5d788b9286864a80bc7b23703f372823bf6c600e/BostonHousing.csv'

def load_boston(csv_path=None):
    """csv_pathまたはBOSTON_CSV_PATHがあればローカルCSV、それ以外は公開CSVを読む。"""
    location = csv_path if csv_path is not None else os.environ.get('BOSTON_CSV_PATH', DATA_URL)
    df = pd.read_csv(location)
    expected = ['crim', 'zn', 'indus', 'chas', 'nox', 'rm', 'age', 'dis',
                'rad', 'tax', 'ptratio', 'b', 'lstat', 'medv']
    if list(df.columns) != expected or df.shape != (506, 14) or df.isna().any().any():
        raise ValueError('想定したBostonHousing.csvの列・行数・欠損状態と異なります。')
    boston = type('Bunch', (), {})()
    boston.data = df.iloc[:, :13].to_numpy()
    boston.target = df['medv'].to_numpy()
    boston.feature_names = np.array([name.upper() for name in expected[:-1]])
    return boston


# %% Notebook cell 6
def ridge(X, y, lam=0):
    """教科書 p.110 の ridge。中心化・標準化してから Ridge 解を返す"""
    X = np.asarray(X, float).copy()
    n, p = X.shape
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    X_bar = X.mean(axis=0)
    s = X.std(axis=0)                              # ddof=0の標準偏差で標準化
    if np.any(s == 0):
        raise ValueError("定数列は除いてください")
    X = (X - X_bar) / s
    y_bar = y.mean()
    yc = y - y_bar
    beta = np.linalg.solve(X.T @ X + n*lam*np.eye(p), X.T @ yc)
    beta = beta / s                                # 元の尺度に戻す
    beta_0 = y_bar - X_bar @ beta
    return {"beta": beta, "beta_0": beta_0}

boston = load_boston()
pick = [0, 4, 5, 7, 10, 12]                        # CRIM, NOX, RM, DIS, PTRATIO, LSTAT
Xb, yb = boston.data[:, pick], boston.target
labels = [str(name) for name in boston.feature_names[pick]]

lam_seq = np.arange(0, 0.6, 0.005)
sd = Xb.std(axis=0)
#図では標準化した尺度の係数 β·s を描く（元の単位のままでは桁がそろわない）
paths = np.array([ridge(Xb, yb, l)["beta"] * sd for l in lam_seq])

fig, ax = plt.subplots(figsize=(9.4, 5.2))
for j, (lab, c) in enumerate(zip(labels, PAL)):
    ax.plot(lam_seq, paths[:, j], color=c, lw=2.3, label=lab)
    ax.annotate(lab, xy=(lam_seq[-1], paths[-1, j]), xytext=(4, 0),
                textcoords="offset points", color=c, fontsize=9, fontweight="bold",
                va="center")
ax.axhline(0, c="#98a4b0", lw=1.0)
ax.set_xlim(0, lam_seq[-1]*1.14)
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"標準化した尺度の $\hat\beta_j$")
ax.set_title("Ridgeの係数パス：個々の係数は単調に縮むとは限らない")
ax.legend(fontsize=9, loc="lower right"); plt.tight_layout(); plt.show()

print("標準化した尺度での係数")
print(f"{'変数':<9}{'λ=0（最小二乗）':>18}{'λ=0.05':>12}{'λ=0.5':>12}")
for j, lab in enumerate(labels):
    print(f"{lab:<9}{paths[0,j]:18.5f}{ridge(Xb,yb,0.05)['beta'][j]*sd[j]:12.5f}"
          f"{ridge(Xb,yb,0.5)['beta'][j]*sd[j]:12.5f}")
print("\nλ→∞で係数は0へ向かうが、有限範囲では各係数の絶対値は単調とは限らない。Ridgeには係数を一律に厳密な0へ切り落とす仕組みはない。")


# %% Notebook cell 8
#固有値による説明：小さい固有値の方向ほど強く縮む
Xs = (Xb - Xb.mean(0)) / Xb.std(0)
n_, p_ = Xs.shape
mu, V = np.linalg.eigh(Xs.T @ Xs)
order = np.argsort(mu)[::-1]; mu = mu[order]; V = V[:, order]

lam_grid = np.geomspace(1e-4, 1.0, 200)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
for j, c in zip(range(p_), PAL):
    a1.semilogx(lam_grid, mu[j]/(mu[j] + n_*lam_grid), color=c, lw=2.3,
                label=rf"$\mu_{{{j+1}}}$ = {mu[j]:.1f}")
a1.axhline(1, c="#98a4b0", lw=1.0, ls=":")
a1.set_xlabel(r"$\lambda$"); a1.set_ylabel(r"縮小率 $\mu_j/(\mu_j+N\lambda)$")
a1.set_title("固有値が小さい方向ほど強く縮む"); a1.legend(fontsize=8.5)

a2.bar(np.arange(1, p_+1), mu, color=BLUE)
a2.set_xlabel("主軸の番号"); a2.set_ylabel(r"$X^TX$ の固有値 $\mu_j$")
a2.set_title("標準化した Boston 6 変数の固有値")
for j, v in enumerate(mu):
    a2.text(j+1, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
fig.tight_layout(); plt.show()

print("条件数 μ_max / μ_min =", round(mu[0]/mu[-1], 2))
print("この比が大きいほど最小二乗解は不安定で、Ridge の効果が大きい。")


# %% Notebook cell 10
#図5.2・図5.3 に色を足したもの
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

#左：|x| は原点で微分できない
xg = np.linspace(-2, 2, 400)
axes[0].plot(xg, np.abs(xg), c=BLUE, lw=2.8, label="$f(x)=|x|$")
for z, c in zip([-1, -0.5, 0, 0.5, 1], plt.cm.plasma(np.linspace(0.1, 0.85, 5))):
    axes[0].plot(xg, z*xg, color=c, lw=1.5, ls="--")
axes[0].plot([], [], color="#a0522d", lw=1.5, ls="--",
             label=r"劣微分 $z\in[-1,1]$ の接線たち")
axes[0].scatter([0], [0], s=110, c=RED, zorder=5)
axes[0].annotate("微分できない", xy=(0, 0), xytext=(0.35, -1.1), color=RED,
                 fontsize=10, arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
axes[0].set_ylim(-1.6, 2.1); axes[0].set_title("図5.2 $|x|$ の原点での劣微分")
axes[0].legend(fontsize=8.5); axes[0].set_xlabel("x")

#中・右：例49
x_seq = np.arange(-2, 2, 0.05)
for ax, expr, ttl, star in [
        (axes[1], x_seq**2 - 3*x_seq + np.abs(x_seq), r"$y=x^2-3x+|x|$", (1., -1.)),
        (axes[2], x_seq**2 + x_seq + 2*np.abs(x_seq), r"$y=x^2+x+2|x|$", (0., 0.))]:
    ax.plot(x_seq, expr, c=BLUE, lw=2.6)
    ax.scatter(*star, s=130, c=RED, zorder=5,
               label=f"極小点 x = {star[0]:.0f}")
    ax.axvline(0, c="#98a4b0", lw=0.9, ls=":")
    ax.set_title(f"図5.3 {ttl}"); ax.set_xlabel("x"); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()

print("左の f(x)=x²-3x+|x| は x>0 で f'=2x-2 なので x=1 で極小。x=0 の劣微分は")
print("   2·0-3+[-1,1] = [-4,-2] で 0 を含まないので x=0 は極小でない。")
print("右の f(x)=x²+x+2|x| は x=0 の劣微分が 0+1+2[-1,1] = [-1,3] ∋ 0 なので x=0 で極小。")
print("→ 微分できなくても、劣微分が 0 を含むかどうかで極小を判定できる。")


# %% Notebook cell 12
def soft_th(lam, x):
    """ソフト閾値作用素 S_λ(x)（教科書 p.115）"""
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0)

fig, ax = plt.subplots(figsize=(7.4, 4.8))
x_seq = np.arange(-10, 10, 0.05)
ax.plot(x_seq, x_seq, c="#98a4b0", lw=1.6, ls=":", label="$y=x$（縮めない場合）")
ax.plot(x_seq, soft_th(5, x_seq), c=BLUE, lw=2.8, label=r"$\mathcal{S}_5(x)$")
ax.plot([-5, -5], [-5, 5], c=ORANGE, ls="--", lw=1.4)
ax.plot([5, 5], [-5, 5], c=ORANGE, ls="--", lw=1.4)
ax.fill_between([-5, 5], -6, 6, color=ORANGE, alpha=0.10)
ax.text(0, 3.2, r"$|x|\leq\lambda$ では 0", ha="center", color=ORANGE,
        fontsize=11, fontweight="bold")
ax.text(-1.5, 1.0, r"$\lambda=5$", fontsize=13, color=RED)
ax.axhline(0, c="#98a4b0", lw=0.9); ax.axvline(0, c="#98a4b0", lw=0.9)
ax.set_xlabel("x"); ax.set_ylabel(r"$\mathcal{S}_\lambda(x)$")
ax.set_title("図5.4 ソフト閾値作用素"); ax.legend(fontsize=9)
plt.tight_layout(); plt.show()

for v in [-8., -5., -2., 0., 3., 5., 9.]:
    print(f"  S_5({v:5.1f}) = {soft_th(5, v):6.2f}")


# %% Notebook cell 13
def lasso(X, y, lam=0, tol=1e-5, max_iter=500):
    """座標降下法による Lasso（教科書 p.116 の lasso）"""
    X = np.asarray(X, float).copy()
    n, p = X.shape
    if lam < 0:
        raise ValueError("lam must be nonnegative")
    X_bar = X.mean(axis=0); s = X.std(axis=0)
    if np.any(s == 0):
        raise ValueError("定数列は除いてください")
    X = (X - X_bar) / s                         # 標準化（1/n Σx² = 1 にする）
    y_bar = y.mean(); yc = y - y_bar
    beta = np.zeros(p); beta_old = np.ones(p)
    it = 0
    while np.max(np.abs(beta - beta_old)) > tol and it < max_iter:
        beta_old = beta.copy()
        for j in range(p):
            idx = [k for k in range(p) if k != j]
            r = yc - X[:, idx] @ beta[idx]      # j 以外で説明しきれなかった残り
            beta[j] = soft_th(lam, X[:, j] @ r / n)
        it += 1
    converged = bool(np.max(np.abs(beta - beta_old)) <= tol)
    beta = beta / s
    return {"beta": beta, "beta_0": y_bar - X_bar @ beta, "iter": it, "converged": converged}

lam_seq = np.arange(0, 3.0, 0.02)
paths_l = np.array([lasso(Xb, yb, l)["beta"] * sd for l in lam_seq])

fig, ax = plt.subplots(figsize=(9.4, 5.2))
for j, (lab, c) in enumerate(zip(labels, PAL)):
    ax.plot(lam_seq, paths_l[:, j], color=c, lw=2.3, label=lab)
    first0 = lam_seq[np.argmax(np.isclose(paths_l[:, j], 0))] \
        if np.any(np.isclose(paths_l[:, j], 0)) else None
    if first0 is not None and first0 > 0:
        ax.scatter([first0], [0], s=70, color=c, zorder=5, edgecolor="white")
ax.axhline(0, c="#98a4b0", lw=1.2)
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"標準化した尺度の $\hat\beta_j$")
ax.set_title("図5.5 Lasso：係数は 0 に到達し、そのタイミングは変数ごとに異なる")
ax.legend(fontsize=9, loc="lower right"); plt.tight_layout(); plt.show()

print("標準化した尺度での係数")
print(f"{'変数':<9}{'λ=0':>11}{'λ=0.5':>11}{'λ=1.5':>11}{'0 になる λ':>12}")
for j, lab in enumerate(labels):
    nz = lam_seq[np.isclose(paths_l[:, j], 0)]
    first = f"{nz[0]:.2f}" if len(nz) else "—"
    print(f"{lab:<9}{paths_l[0,j]:11.5f}{lasso(Xb,yb,0.5)['beta'][j]*sd[j]:11.5f}"
          f"{lasso(Xb,yb,1.5)['beta'][j]*sd[j]:11.5f}{first:>12}")

from sklearn.linear_model import Lasso
Xstd = (Xb - Xb.mean(0)) / Xb.std(0)
sk = Lasso(alpha=0.5, tol=1e-10, max_iter=50000).fit(Xstd, yb)
print("\nsklearn の Lasso（標準化後、alpha=0.5）:", np.round(sk.coef_, 5))
print("自作（標準化後の尺度に直したもの）      :",
      np.round(lasso(Xb, yb, 0.5)["beta"] * Xb.std(0), 5))


# %% Notebook cell 16
#図5.6 制約領域と等高線
def draw_constraint(ax, kind, beta_hat, Sxx, C, title):
    b1 = np.linspace(-4.0, 5.0, 700); b2 = np.linspace(-4.0, 7.0, 700)
    B1, B2 = np.meshgrid(b1, b2)
    d1, d2 = B1 - beta_hat[0], B2 - beta_hat[1]
    Z = Sxx[0, 0]*d1**2 + 2*Sxx[0, 1]*d1*d2 + Sxx[1, 1]*d2**2
    ax.contour(B1, B2, Z, levels=np.geomspace(0.3, 260, 9),
               colors=[BLUE], linewidths=1.0, alpha=0.75)
    if kind == "lasso":
        t = np.array([[C, 0], [0, C], [-C, 0], [0, -C], [C, 0]])
        ax.plot(t[:, 0], t[:, 1], c=ORANGE, lw=2.6)
        ax.fill(t[:, 0], t[:, 1], color=ORANGE, alpha=0.14)
    else:
        th = np.linspace(0, 2*np.pi, 300)
        ax.plot(C*np.cos(th), C*np.sin(th), c=AQUA, lw=2.6)
        ax.fill(C*np.cos(th), C*np.sin(th), color=AQUA, alpha=0.14)
    #制約のもとでの最小点を数値的に探す
    mask = (np.abs(B1) + np.abs(B2) <= C) if kind == "lasso" else (B1**2 + B2**2 <= C**2)
    Zi = np.where(mask, Z, np.inf)
    i, j = np.unravel_index(np.argmin(Zi), Zi.shape)
    ax.scatter([B1[i, j]], [B2[i, j]], s=140, c=RED, zorder=6, edgecolor="white",
               label=f"格子上の近似解 ({B1[i,j]:.2f}, {B2[i,j]:.2f})")
    ax.scatter(*beta_hat, s=120, marker="X", c="#1F2328", zorder=6,
               label=r"最小二乗解 $(\hat\beta_1,\hat\beta_2)$")
    ax.axhline(0, c="#98a4b0", lw=0.9); ax.axvline(0, c="#98a4b0", lw=0.9)
    ax.set_aspect("equal")                      # 円がつぶれないようにする
    ax.set_xlim(-3.6, 4.6); ax.set_ylim(-3.6, 6.6)
    ax.set_xlabel(r"$\beta_1$"); ax.set_ylabel(r"$\beta_2$")
    ax.set_title(title, fontsize=11); ax.legend(fontsize=8.5, loc="upper right")

beta_hat = np.array([2.2, 4.4])
Sxx = np.array([[9.0, 5.0], [5.0, 4.0]])
fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
draw_constraint(axes[0], "lasso", beta_hat, Sxx, 2.6,
                "Lasso（制約条件がひし形）\n頂点で接すると係数が 0 になる")
draw_constraint(axes[1], "ridge", beta_hat, Sxx, 2.6,
                "Ridge（制約条件が円）\nL1制約のような頂点がない")
fig.suptitle("図5.6 同じ楕円に、ひし形と円をあてる", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.90]); plt.show()


# %% Notebook cell 18
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def regularization_cv(X, y, lambdas, seed=0):
    """各学習fold内で標準化し、同じ10分割・MSEで両モデルを比較する。"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    splits = list(KFold(n_splits=10, shuffle=True, random_state=seed).split(X))
    errors_l = np.zeros((len(lambdas), len(splits)))
    errors_r = np.zeros_like(errors_l)
    for fold, (tr, te) in enumerate(splits):
        for i, lam in enumerate(lambdas):
            lm = make_pipeline(StandardScaler(), Lasso(alpha=lam, tol=1e-8, max_iter=50000))
            rm = make_pipeline(StandardScaler(), Ridge(alpha=len(tr)*lam))
            lm.fit(X[tr], y[tr]); rm.fit(X[tr], y[tr])
            errors_l[i, fold] = np.mean((y[te] - lm.predict(X[te]))**2)
            errors_r[i, fold] = np.mean((y[te] - rm.predict(X[te]))**2)
    return dict(lasso_mse=errors_l.mean(1),
                lasso_se=errors_l.std(1, ddof=1)/np.sqrt(len(splits)),
                ridge_mse=errors_r.mean(1),
                fold_train_sizes=[len(tr) for tr, _ in splits])

alphas = np.geomspace(0.01, 6.0, 60)  #この配列は両モデルともNotebookのλ
cv_boston = regularization_cv(Xb, yb, alphas)
mse_mean, mse_se = cv_boston['lasso_mse'], cv_boston['lasso_se']
nnz = np.array([np.count_nonzero(make_pipeline(StandardScaler(),
    Lasso(alpha=a, tol=1e-8, max_iter=50000)).fit(Xb, yb).named_steps['lasso'].coef_)
    for a in alphas])
i_min = int(np.argmin(mse_mean))
thresh = mse_mean[i_min] + mse_se[i_min]
i_1se = int(np.max(np.flatnonzero(mse_mean <= thresh)))
i_ridge = int(np.argmin(cv_boston['ridge_mse']))

fig, ax = plt.subplots(figsize=(9.6, 5.2))
ax.errorbar(np.log(alphas), mse_mean, yerr=mse_se, fmt='o', ms=4.5, color=RED,
            ecolor='#b9c2cc', elinewidth=1.2, capsize=3, label='10-fold CVのMSE')
ax.axvline(np.log(alphas[i_min]), c=BLUE, ls='--', lw=1.8,
           label=rf'最小CV誤差のλ = {alphas[i_min]:.3f}')
ax.axvline(np.log(alphas[i_1se]), c=ORANGE, ls='--', lw=1.8,
           label=rf'1標準誤差ルール λ = {alphas[i_1se]:.3f}')
ax.set_xlabel(r'$\log\lambda$'); ax.set_ylabel('平均二乗誤差')
ax.set_title('LassoのλをCVで選ぶ（上軸は全データで再fitした非ゼロ係数数）', pad=28)
axt = ax.twiny(); axt.set_xlim(ax.get_xlim())
sel = np.arange(0, len(alphas), 6)
axt.set_xticks(np.log(alphas)[sel]); axt.set_xticklabels(nnz[sel], fontsize=9)
ax.legend(fontsize=9); plt.tight_layout(); plt.show()
print(f'CV最小: λ={alphas[i_min]:.4f}, MSE={mse_mean[i_min]:.4f}, 非ゼロ={nnz[i_min]}')
print(f'1標準誤差: λ={alphas[i_1se]:.4f}, MSE={mse_mean[i_1se]:.4f}, 非ゼロ={nnz[i_1se]}')
print(f'RidgeのCV最小: λ={alphas[i_ridge]:.4f}, MSE={cv_boston["ridge_mse"][i_ridge]:.4f}')
print('最終fit時のRidge alpha=Nλ:', len(yb)*alphas[i_ridge])
print('CVで選択した値は候補グリッド内の最小。独立テスト上の誤差ではない。')


# %% Notebook cell 20
#解答と確認用の実装（まず自分で解いてから実行すること）
print("=== 演習 6-1 ===")
s_val, lam_val = 0.8, 0.3
bg = np.linspace(-1, 1, 2001)
Lb = 0.5*(bg - s_val)**2 + lam_val*np.abs(bg)      # 定数項を除いた L
print(f"  数値的な最小点 : {bg[int(np.argmin(Lb))]:.4f}")
print(f"  S_λ(s)         : {soft_th(lam_val, s_val):.4f}")

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(bg, Lb, c=BLUE, lw=2.4, label=r"$L(\beta)$")
ax.plot(bg, 0.5*(bg - s_val)**2, c="#98a4b0", lw=1.6, ls=":", label="二乗誤差の項のみ")
ax.scatter([soft_th(lam_val, s_val)], [Lb[int(np.argmin(Lb))]], s=120, c=RED, zorder=5,
           label=r"$\mathcal{S}_{0.3}(0.8)=0.5$")
ax.axvline(s_val, c=ORANGE, ls="--", lw=1.4, label=r"罰則がなければ $\beta=s=0.8$")
ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$L(\beta)$")
ax.set_title("罰則が最小点を原点方向へ λ だけずらす"); ax.legend(fontsize=9)
plt.tight_layout(); plt.show()

print("\n=== 演習 6-2 ===")
def sparse_experiment(sparse=True, N=80, p=60, n_nz=5, seed=3):
    rg2 = np.random.default_rng(seed)
    bt = np.zeros(p)
    if sparse:
        bt[:n_nz] = rg2.normal(0, 2.5, n_nz)
    else:
        bt[:] = rg2.normal(0, 0.35, p)
    Xtr = rg2.standard_normal((N, p)); ytr = Xtr @ bt + rg2.standard_normal(N)
    Xte = rg2.standard_normal((400, p)); yte = Xte @ bt + rg2.standard_normal(400)
    al = np.geomspace(0.01, 3.0, 40)
    cv_result = regularization_cv(Xtr, ytr, al, seed=0)
    il = int(np.argmin(cv_result['lasso_mse']))
    ir = int(np.argmin(cv_result['ridge_mse']))
    lc = make_pipeline(StandardScaler(), Lasso(alpha=al[il], tol=1e-8, max_iter=50000)).fit(Xtr, ytr)
    rc = make_pipeline(StandardScaler(), Ridge(alpha=N*al[ir])).fit(Xtr, ytr)
    mse_l = np.mean((yte - lc.predict(Xte))**2)
    mse_r = np.mean((yte - rc.predict(Xte))**2)
    sel = np.flatnonzero(lc.named_steps['lasso'].coef_ != 0)
    true_nz = np.flatnonzero(bt != 0)
    return dict(lam_l=float(al[il]), lam_r=float(al[ir]), alpha_r=float(N*al[ir]), mse_l=float(mse_l), mse_r=float(mse_r),
                hit=len(set(sel) & set(true_nz)), extra=len(set(sel) - set(true_nz)),
                n_true=len(true_nz))

r_sp = sparse_experiment(True)
print(f"  (a) Lasso の λ = {r_sp['lam_l']:.4f}   Ridge の λ = {r_sp['lam_r']:.4f}")
print(f"  (b) テスト二乗誤差  Lasso {r_sp['mse_l']:.4f}   Ridge {r_sp['mse_r']:.4f}")
print(f"  (c) 真の非ゼロ {r_sp['n_true']} 個中 {r_sp['hit']} 個を選択、"
      f"余計に {r_sp['extra']} 個")
r_dn = sparse_experiment(False)
print(f"  (d) すべて非ゼロの場合  Lasso {r_dn['mse_l']:.4f}   "
      f"Ridge {r_dn['mse_r']:.4f}")
print("      これは1つのseedと探索範囲での比較。疎・密という構造だけで優劣は保証されない。")

print("\n=== 演習 6-3 ===")
lam_g = np.arange(0, 3.0, 0.05)
raw = np.array([lasso(Xb, yb, l)["beta"] for l in lam_g])          # 標準化あり（自作関数の中で）
#標準化なしの座標降下法
def lasso_nostd(X, y, lam, tol=1e-5, max_iter=800):
    n, p = X.shape
    yc = y - y.mean(); Xc = X - X.mean(0)
    beta = np.zeros(p); old = np.ones(p); it = 0
    while np.max(np.abs(beta-old)) > tol and it < max_iter:
        old = beta.copy()
        for j in range(p):
            idx = [k for k in range(p) if k != j]
            r = yc - Xc[:, idx] @ beta[idx]
            beta[j] = soft_th(lam, Xc[:, j] @ r / n) / (Xc[:, j] @ Xc[:, j] / n)
        it += 1
    return beta
nostd = np.array([lasso_nostd(Xb, yb, l) for l in lam_g])

fig, axs = plt.subplots(1, 2, figsize=(13.0, 4.6))
for j, (lab, c) in enumerate(zip(labels, PAL)):
    axs[0].plot(lam_g, raw[:, j] * Xb.std(0)[j], color=c, lw=2.2, label=lab)
    axs[1].plot(lam_g, nostd[:, j] * Xb.std(0)[j], color=c, lw=2.2, label=lab)
axs[0].set_title("標準化してから Lasso"); axs[1].set_title("標準化せずに Lasso")
for a in axs:
    a.axhline(0, c="#98a4b0", lw=1.0); a.set_xlabel(r"$\lambda$")
    a.set_ylabel("標準化尺度に直した係数"); a.legend(fontsize=8)
fig.tight_layout(); plt.show()
print("  各変数の標準偏差:", {l: round(float(v), 3) for l, v in zip(labels, Xb.std(0))})
print("  (a)(b) 標準偏差はNOXが約0.12、PTRATIOが約2.16、CRIMが約8.59と異なるため、")
print("        同じ罰則でも縮み方が変わる。標準偏差が小さい変数ほど係数が大きく出るので、")
print("        標準化しないと「単位の選び方」が変数選択を左右してしまう。")
