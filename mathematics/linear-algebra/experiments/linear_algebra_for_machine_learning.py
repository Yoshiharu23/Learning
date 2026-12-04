# -*- coding: utf-8 -*-
"""linear_algebra_for_machine_learning

初回移行元: mathematics/linear-algebra/notebooks/linear_algebra_for_machine_learning.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'linear_algebra_for_machine_learning')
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



# %% Notebook cell 4
#使うライブラリをまとめて読み込む
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Notebook-only: %matplotlib inline

#グラフで日本語を使えるようにする（環境にある日本語フォントを選ぶ）
from matplotlib import font_manager
font_candidates = ['Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic',
                   'IPAGothic', 'Hiragino Sans', 'Yu Gothic', 'Meiryo']
installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = [name for name in font_candidates if name in installed_fonts] + ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
#日本語が四角に化けるときは次の行を実行してから、ランタイムを再起動する
#!apt-get -y install fonts-ipafont-gothic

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


# %% Notebook cell 7
#掃き出し法（ガウス・ジョルダン法）を、教科書のルール 1・2・3 の順に書き下す
def sweep(M, verbose=False):
    """行列 M を標準形に変形し、(標準形, 階数) を返す。M 自身は変更しない。"""
    A = M.astype(float).copy()
    rows, cols = A.shape
    r = 0                                   # いま主成分を置きたい行
    for c in range(cols):
        if r >= rows:
            break
        #ルール2: 第 c 列で絶対値最大の行を選んで入れ替える（部分ピボット選択）
        piv = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[piv, c]) < 1e-12:          # この列に主成分は立たない
            continue
        A[[r, piv]] = A[[piv, r]]
        #ルール1: 主成分を 1 にする
        A[r] = A[r] / A[r, c]
        #ルール3: 同じ列の他の行をすべて 0 にする
        for i in range(rows):
            if i != r:
                A[i] = A[i] - A[i, c] * A[r]
        if verbose:
            print(f"第{c}列を処理 → 主成分を第{r}行に配置")
            print(np.round(A, 3), "\n")
        r += 1
    return A, r                              # r がそのまま階数になる

A = np.array([[1., 2., 1.], [2., 3., 1.], [1., 2., 2.]])
std, rank_augmented = sweep(np.hstack([A, np.eye(3)]))   # [A | I] を掃き出す
_, rank = sweep(A)                            # 係数行列自体の階数を確認
Ainv = std[:, 3:]                              # 右半分が A^{-1}

print("階数 :", rank)
print("掃き出しで得た A^{-1} =\n", np.round(Ainv, 6))
print("np.linalg.inv との一致 :", np.allclose(Ainv, np.linalg.inv(A)))
print("A @ A^{-1} = I の検算  :", np.allclose(A @ Ainv, np.eye(3)))


# %% Notebook cell 9
B = np.array([[1., 2.], [2., 4.], [3., 6.]])   # 第2列は第1列の2倍
std_B, rank_B = sweep(B)
print("B の標準形 =\n", np.round(std_B, 3))
print(f"列数 = {B.shape[1]}, rank = {rank_B}  → 列は2本あるが独立な情報は1本")

S = np.array([[1., 2.], [2., 4.]])             # 正則でない正方行列
try:
    np.linalg.inv(S)
except np.linalg.LinAlgError as e:
    print("\ninv(S) は失敗 :", e)
print("lstsq ならノルム最小の最小二乗解を返す :",
      np.round(np.linalg.lstsq(S, np.array([1., 2.]), rcond=None)[0], 4))


# %% Notebook cell 11
def draw_unit_square_map(ax, A, title):
    """単位正方形が A によってどう写るかを描く"""
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float).T   # 2 x 5
    img = A @ sq
    ax.fill(sq[0], sq[1], color=BLUE, alpha=0.18, label="元の単位正方形")
    ax.plot(sq[0], sq[1], color=BLUE, lw=1.6)
    ax.fill(img[0], img[1], color=ORANGE, alpha=0.25, label="A で写した像")
    ax.plot(img[0], img[1], color=ORANGE, lw=2.2)
    for col, c, name, dy in zip(A.T, [AQUA, VIOLET], ["1列目", "2列目"], [0.16, -0.24]):
        ax.annotate("", xy=col, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color=c))
        ax.text(col[0]*1.04 + 0.06, col[1]*1.04 + dy, name, color=c,
                fontweight="bold", fontsize=9)
    ax.axhline(0, color="#98a4b0", lw=0.8); ax.axvline(0, color="#98a4b0", lw=0.8)
    ax.set_aspect("equal")
    #像と列ベクトル全体が見えるように表示範囲を決める
    lo = min(float(sq.min()), float(img.min()), float(A.min()), 0.0) - 0.7
    hi = max(float(sq.max()), float(img.max()), float(A.max())) + 0.7
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"{title}\ndet = {np.linalg.det(A):.2f}", fontsize=11)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
draw_unit_square_map(axes[0], np.array([[2., 1.], [1., 2.]]), "det > 0（向きを保つ）")
draw_unit_square_map(axes[1], np.array([[1., 2.], [2., 4.]]), "det = 0（面積が潰れる）")
draw_unit_square_map(axes[2], np.array([[1., 2.], [2., 1.]]), "det < 0（向きが裏返る）")
axes[0].legend(loc="lower right", fontsize=8.5)
fig.suptitle("行列式は「単位正方形の像の符号つき面積」", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.92]); plt.show()


# %% Notebook cell 13
A = np.array([[2., -1., 5.], [0., 1., 1.], [1., 0., 3.]])
B = np.array([[1., 2., 1.], [2., 3., 1.], [1., 2., 2.]])

print(f"det(A)        = {np.linalg.det(A): .6f}")
print(f"det(B)        = {np.linalg.det(B): .6f}")
print(f"det(A)·det(B) = {np.linalg.det(A)*np.linalg.det(B): .6f}")
print(f"det(A @ B)    = {np.linalg.det(A @ B): .6f}   ← 命題2の前半")
print(f"det(A.T)      = {np.linalg.det(A.T): .6f}   ← 命題2の後半")

#Vandermonde 行列（例7）: a が相異なれば det ≠ 0 → 多項式回帰の設計行列が正則になる根拠
a = np.array([1., 2., 3., 5.])
V = np.vander(a, increasing=True)
prod = np.prod([a[j]-a[i] for i in range(4) for j in range(i+1, 4)])
print("\nVandermonde 行列 =\n", V)
print(f"det = {np.linalg.det(V):.4f}   Π(a_j - a_i) = {prod:.4f}")


# %% Notebook cell 16
def rank_nullity(A, name):
    n = A.shape[1]
    r = np.linalg.matrix_rank(A)
    return dict(name=name, n=n, rank=r, nullity=n - r)

rg0 = np.random.default_rng(0)
mats = [
    (np.array([[2., 0., -2.], [3., -1., -1.], [1., 1., -3.]]), "列が従属な 3×3"),
    (np.array([[1., 2.], [2., 4.], [3., 6.]]),                 "3×2（2列目 = 1列目×2）"),
    (rg0.standard_normal((5, 3)),                              "5×3（乱数）"),
    (rg0.standard_normal((3, 5)),                              "3×5（N < p の状況）"),
]
reps = [rank_nullity(A, nm) for A, nm in mats]

fig, ax = plt.subplots(figsize=(9.0, 4.2))
ypos = np.arange(len(reps))
ax.barh(ypos, [r["rank"] for r in reps], color=BLUE, height=0.55,
        label="像の次元 = rank(A)")
ax.barh(ypos, [r["nullity"] for r in reps], left=[r["rank"] for r in reps],
        color=ORANGE, height=0.55, label="核の次元 = n − rank(A)")
for i, r in enumerate(reps):
    ax.text(r["n"] + 0.12, i, f'列数 n = {r["n"]}', va="center",
            color="#41505e", fontsize=10)
    ax.text(r["rank"]/2, i, str(r["rank"]), va="center", ha="center",
            color="white", fontweight="bold")
    if r["nullity"]:
        ax.text(r["rank"] + r["nullity"]/2, i, str(r["nullity"]), va="center",
                ha="center", color="white", fontweight="bold")
ax.set_yticks(ypos); ax.set_yticklabels([r["name"] for r in reps])
ax.set_xlim(0, 7.0); ax.set_xlabel("次元")
ax.set_title("命題 4：像の次元 + 核の次元 = 列数 n")
ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
plt.tight_layout(); plt.show()

for r in reps:
    print(f'{r["name"]:24s} rank={r["rank"]}  nullity={r["nullity"]}  '
          f'和={r["rank"]+r["nullity"]} = n={r["n"]}')


# %% Notebook cell 19
S = np.array([[2., 1.], [1., 2.]])
vals, vecs = np.linalg.eigh(S)              # 実対称行列には eigh を使う

th = np.linspace(0, 2*np.pi, 400)
unit = np.vstack([np.cos(th), np.sin(th)])  # 単位円上の点（2 x 400）
img = S @ unit

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

#左: 単位円 → 楕円、固有方向は伸びるだけ
a1.plot(unit[0], unit[1], color=BLUE, lw=2, label="単位円")
a1.plot(img[0], img[1], color=ORANGE, lw=2.4, label="S で写した楕円")
for k, c in zip(range(2), [AQUA, VIOLET]):
    v = vecs[:, k]
    a1.plot([-3.2*v[0], 3.2*v[0]], [-3.2*v[1], 3.2*v[1]],
            ls="--", lw=1.0, color="#9aa5b1")
    a1.annotate("", xy=vals[k]*v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.6, color=c))
    a1.text(vals[k]*v[0]*1.10 + 0.12, vals[k]*v[1]*1.10 + 0.18, f"λ={vals[k]:.0f}",
            color=c, fontweight="bold", fontsize=11)
a1.set_aspect("equal"); a1.set_xlim(-3.4, 3.4); a1.set_ylim(-3.4, 3.4)
a1.set_title("固有方向だけが向きを変えない"); a1.legend(loc="lower left", fontsize=9)

#右: 固有方向でない矢印は向きが変わる
for ang in np.deg2rad([20, 70, 110, 160]):
    v = np.array([np.cos(ang), np.sin(ang)]); w = S @ v
    a2.annotate("", xy=v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#9aa5b1"))
    a2.annotate("", xy=w, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color=ORANGE))
    a2.plot([v[0], w[0]], [v[1], w[1]], ls=":", lw=0.9, color=ORANGE)
for k, c in zip(range(2), [AQUA, VIOLET]):
    v = vecs[:, k]
    a2.annotate("", xy=v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#9aa5b1"))
    a2.annotate("", xy=vals[k]*v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.8, color=c))
a2.set_aspect("equal"); a2.set_xlim(-3.4, 3.4); a2.set_ylim(-0.7, 3.4)
a2.set_title("灰 = 掛ける前／橙 = S を掛けた後", fontsize=12)
fig.tight_layout(); plt.show()

for k in range(2):
    v = vecs[:, k]
    print(f"λ={vals[k]:.0f}  v={np.round(v,4)}  S@v={np.round(S@v,4)}  "
          f"λ*v={np.round(vals[k]*v,4)}  一致:{np.allclose(S@v, vals[k]*v)}")


# %% Notebook cell 22
def gram_schmidt(A):
    """A の列に Gram-Schmidt を適用し、正規直交な列をもつ Q を返す"""
    Q = np.zeros_like(A, dtype=float)
    for j in range(A.shape[1]):
        u = A[:, j].copy()                       # copy しないと A を壊す
        for k in range(j):
            u = u - (Q[:, k] @ u) * Q[:, k]      # 内積（スカラー）× 方向ベクトル
        length = np.linalg.norm(u)
        if length < 1e-12:
            raise ValueError(f"第{j}列は既存の列の一次結合（一次従属）")
        Q[:, j] = u / length
    return Q

A = np.array([[1., 1.], [1., 0.], [0., 1.]])     # v1=(1,1,0), v2=(1,0,1)
Q = gram_schmidt(A)
R = Q.T @ A

print("Q =\n", np.round(Q, 6))
print("Q^T Q = I :", np.allclose(Q.T @ Q, np.eye(2)))
print("Q R = A   :", np.allclose(Q @ R, A), " ← 基底を取り替えただけで情報は落ちていない")
print("R =\n", np.round(R, 6), " ← 上三角になる")

Q2, R2 = np.linalg.qr(A)                          # ライブラリの QR 分解
print("\nnp.linalg.qr との列ごとの比較（符号は反転しうる）:")
for j in range(2):
    print(f"  第{j}列  同符号={np.allclose(Q[:,j], Q2[:,j])}  "
          f"逆符号={np.allclose(Q[:,j], -Q2[:,j])}")


# %% Notebook cell 25
mats = [
    (np.array([[2., 0.5], [0.5, 1.]]), "正定値（λ>0 が 2 つ）"),
    (np.array([[1., 1.], [1., 1.]]),   "非負定値だが正定値でない（λ=0 を含む）"),
    (np.array([[1., 0.], [0., -1.]]),  "不定（λ の符号が混在）"),
]
u = np.linspace(-2.5, 2.5, 200)
U, V = np.meshgrid(u, u)

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
for ax, (A, title) in zip(axes, mats):
    Z = A[0, 0]*U**2 + 2*A[0, 1]*U*V + A[1, 1]*V**2      # x^T A x
    lv = np.linspace(Z.min(), Z.max(), 13)
    cs = ax.contourf(U, V, Z, levels=lv, cmap="RdBu_r", alpha=0.9)
    ax.contour(U, V, Z, levels=lv, colors="#41505e", linewidths=0.6)
    #非負定値の例では、最小値0の等高線をcontourだけでは描けないため明示する
    w, directions = np.linalg.eigh(A)
    if np.all(w > 1e-12):
        ax.scatter([0], [0], color="#101010", s=18, zorder=4)  #正定値: 零集合は原点
    elif np.all(w >= -1e-12):
        direction = directions[:, np.argmin(np.abs(w))]
        extent = 2.5 / np.max(np.abs(direction))
        t = np.linspace(-extent, extent, 200)
        ax.plot(t * direction[0], t * direction[1], color="#101010", lw=2.0)
    else:
        ax.contour(U, V, Z, levels=[0.0], colors=["#101010"], linewidths=2.0)
    ax.set_title(f"{title}\nλ = {w[0]:.2f},  {w[1]:.2f}", fontsize=10.5)
    ax.set_aspect("equal"); ax.grid(False)
    fig.colorbar(cs, ax=ax, fraction=0.046)
fig.suptitle("二次形式 $x^{T}Ax$ の等高線（黒い線・点が値 0）", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.90]); plt.show()

xs = np.random.default_rng(1).standard_normal((2000, 2))
for A, title in mats:
    w = np.linalg.eigvalsh(A)
    q = np.einsum("ij,jk,ik->i", xs, A, xs)              # 各行について x^T A x
    print(f"{title:38s} 固有値 {np.round(w,3)}   x^T A x の最小値 {q.min(): .3f}")


# %% Notebook cell 28
rg = np.random.default_rng(3)
X = rg.standard_normal((6, 3))
X[:, 2] = X[:, 0] + X[:, 1]                 # 第3列を従属にする → rank = 2
U, s, Vt = np.linalg.svd(X, full_matrices=False)

print("特異値 s       =", np.round(s, 6))
print("s^2            =", np.round(s**2, 6))
print("X^T X の固有値 =", np.round(np.sort(np.linalg.eigvalsh(X.T @ X))[::-1], 6))
print("rank(X)        =", np.linalg.matrix_rank(X), "← 0 でない特異値の個数")
print("X = U S V^T の復元 :", np.allclose(U @ np.diag(s) @ Vt, X))

y = rg.standard_normal(6)
beta_ls, *_ = np.linalg.lstsq(X, y, rcond=None)
s_plus = np.array([1/si if si > 1e-10 else 0.0 for si in s])   # 擬似逆を自作
beta_pinv = Vt.T @ np.diag(s_plus) @ U.T @ y

print("\nlstsq の解   :", np.round(beta_ls, 6))
print("擬似逆の解   :", np.round(beta_pinv, 6))
print("残差が等しい :", np.allclose(X @ beta_ls, X @ beta_pinv))
print("ノルム       :", round(float(np.linalg.norm(beta_ls)), 6),
      "（同じ残差を与える解の中で最小）")


# %% Notebook cell 30
#解答と確認用の実装（まず自分で解いてから実行すること）
print("=== 演習1 ===")
rg = np.random.default_rng(7)
N, p = 3, 5
X = np.hstack([np.ones((N, 1)), rg.standard_normal((N, p))])      # N < p+1
print(f"(a) X:{X.shape}  rank(X)={np.linalg.matrix_rank(X)}  "
      f"rank(X^T X)={np.linalg.matrix_rank(X.T@X)} < {p+1} → 命題1より正則でない")

X2 = rg.standard_normal((10, 4)); X2[:, 3] = X2[:, 1]             # 2列が等しい
print(f"(b) X2:{X2.shape} rank={np.linalg.matrix_rank(X2)} < 4  "
      f"det(X2^T X2) = {np.linalg.det(X2.T@X2):.3e} ≈ 0")

X3 = rg.standard_normal((20, 6))
print(f"(c) rank(X3)={np.linalg.matrix_rank(X3)}  "
      f"rank(X3^T X3)={np.linalg.matrix_rank(X3.T@X3)} で一致")

print("\n=== 演習2 ===")
V = np.array([[1., 1., 2.], [1., 0., 1.], [0., 1., 1.]])
print("v3 = v1 + v2 :", np.allclose(V[:, 2], V[:, 0] + V[:, 1]))
try:
    gram_schmidt(V)
except ValueError as e:
    print("→ 例外:", e)
print("rank =", np.linalg.matrix_rank(V), "（3列あっても独立な方向は 2 本）")

print("\n=== 演習3 ===")
A = np.array([[2., 1.], [1., 2.]])
base = np.linalg.eigvalsh(A)
print("A の固有値 :", np.round(base, 4), "→ 1 と 3")
for lam in [0.0, 0.1, 1.0, 5.0]:
    w = np.linalg.eigvalsh(A + lam*np.eye(2))
    print(f"  λ={lam:<4} 固有値={np.round(w,4)}  "
          f"det={np.linalg.det(A + lam*np.eye(2)):.4f}")

Xd = np.array([[1., 1.], [2., 2.], [3., 3.]])      # 2列が等しい
G = Xd.T @ Xd
print("\n2列が等しい X^T X の固有値 :", np.round(np.linalg.eigvalsh(G), 6),
      "→ 0 を含むので正則でない")
for lam in [0.0, 0.5, 2.0]:
    print(f"  +{lam}I の固有値 :", np.round(np.linalg.eigvalsh(G + lam*np.eye(2)), 6),
          f"  det={np.linalg.det(G + lam*np.eye(2)):.4f}")
