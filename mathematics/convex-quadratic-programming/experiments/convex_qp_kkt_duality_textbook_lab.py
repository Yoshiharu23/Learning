# -*- coding: utf-8 -*-
"""convex_qp_kkt_duality_textbook_lab

初回移行元: mathematics/convex-quadratic-programming/notebooks/convex_qp_kkt_duality_textbook_lab.ipynb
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / 'convex_qp_kkt_duality_textbook_lab')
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

np.set_printoptions(precision=6, suppress=True)

# 教科書の式 (A.2.32) ～ (A.2.34)
# g1(x)= x1+x2-4 <= 0
# g2(x)=-2x1+x2-4 <= 0
# g3(x)= x1-5x2+2 <= 0
A = np.array([[1., 1.], [-2., 1.], [1., -5.]])
a0 = np.array([-4., -4., 2.])

def g(x):
    return A @ np.asarray(x) + a0

def objective(x, c):
    x = np.asarray(x)
    return 0.5 * np.dot(x-c, x-c)

def objective_grad(x, c):
    return np.asarray(x) - c

print('A =\n', A)
print('a0 =', a0)
print('制約 g_i(x) <= 0：', ['x1+x2-4', '-2*x1+x2-4', 'x1-5*x2+2'])


# %% Notebook cell 6
H = A @ A.T
print('H =\n', H)
print('H の固有値 =', np.linalg.eigvalsh(H))
assert np.all(np.linalg.eigvalsh(H) > -1e-10)
assert np.allclose(H, np.array([[2, -1, -4], [-1, 5, -7], [-4, -7, 26]]))
print('教科書 (A.2.37) の H と一致します。')


# %% Notebook cell 8
def solve_primal(c):
    c = np.asarray(c, dtype=float)
    return minimize(
        lambda x: objective(x, c),
        x0=np.array([0.0, 1.0]),
        jac=lambda x: objective_grad(x, c),
        constraints=[{
            'type': 'ineq',
            'fun': lambda x: -g(x),
            'jac': lambda x: -A,
        }],
        method='SLSQP',
        options={'ftol': 1e-12, 'maxiter': 1000},
    )

def solve_dual(c):
    c = np.asarray(c, dtype=float)
    q = a0 + A @ c
    result = minimize(
        fun=lambda lam: 0.5 * lam @ H @ lam - q @ lam,
        x0=np.zeros(3),
        jac=lambda lam: H @ lam - q,
        bounds=[(0.0, None)]*3,
        method='SLSQP',
        options={'ftol': 1e-12, 'maxiter': 1000},
    )
    return result

def analyze_case(c, title=''):
    c = np.asarray(c, dtype=float)
    primal = solve_primal(c)
    dual = solve_dual(c)
    assert primal.success, primal.message
    assert dual.success, dual.message
    x_p = primal.x
    lam = np.maximum(dual.x, 0.0)
    x_recovered = c - A.T @ lam
    q = a0 + A @ c
    pval = objective(x_p, c)
    dval = q @ lam - 0.5 * lam @ H @ lam
    gap = pval - dval
    print('===', title, '===')
    print('中心 c                 =', c)
    print('主問題の最適解 x*       =', x_p)
    print('双対解 λ*              =', lam)
    print('双対解から復元した x*    =', x_recovered)
    print('制約 g_i(x*)           =', g(x_p))
    print('主問題の最小値         =', pval)
    print('双対問題の最大値       =', dval)
    print('双対ギャップ           =', gap)
    print('相補性 λ_i g_i(x*)      =', lam * g(x_p))
    print('停留条件の残差         =', x_p - c + A.T @ lam)
    print('正の乗数の制約番号     =', list(np.flatnonzero(lam > 1e-7) + 1))
    assert np.all(g(x_p) <= 1e-6)
    assert np.all(lam >= -1e-8)
    assert np.linalg.norm(x_p - x_recovered) < 1e-5
    assert abs(gap) < 1e-6
    assert np.max(np.abs(lam*g(x_p))) < 1e-5
    return {'c': c, 'x': x_p, 'lambda': lam, 'pval': pval, 'dval': dval, 'gap': gap}


# %% Notebook cell 10
case_A2 = analyze_case([2,4], title='例題 A.2')
assert np.allclose(case_A2['lambda'], [1,0,0], atol=1e-6)
assert np.allclose(case_A2['x'], [1,3], atol=1e-6)
assert np.isclose(case_A2['pval'], 1.0)


# %% Notebook cell 12
def plot_case(result, title, xlim=(-3.5, 7.5), ylim=(-3.0, 7.5)):
    c, xstar, lam = result['c'], result['x'], result['lambda']
    x1 = np.linspace(*xlim, 350)
    x2 = np.linspace(*ylim, 350)
    XX, YY = np.meshgrid(x1, x2)
    feasible = np.ones_like(XX, dtype=bool)
    for i in range(3):
        feasible &= (a0[i] + A[i,0]*XX + A[i,1]*YY <= 0)
    Z = 0.5*((XX-c[0])**2+(YY-c[1])**2)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.contourf(XX, YY, feasible.astype(int), levels=[0.5,1.5], alpha=.18)
    vals = np.unique(np.r_[max(result['pval'],0.1), [0.5, 1,2,4,7,11,17,25]])
    vals = np.sort(vals)
    ax.contour(XX,YY,Z,levels=vals, alpha=.65)
    for i in range(3):
        yy = (-a0[i]-A[i,0]*x1)/A[i,1]
        ax.plot(x1, yy, linewidth=2.9 if lam[i]>1e-6 else 1.3,
                label=f'g{i+1}=0'+(' (active multiplier)' if lam[i]>1e-6 else ''))
    ax.scatter(*c, marker='x', s=125, linewidths=2.5, label='center c')
    ax.scatter(*xstar, marker='*', s=220, edgecolors='k', linewidths=.65, label='optimum x*', zorder=10)
    ax.plot([c[0],xstar[0]],[c[1],xstar[1]],'--',alpha=.6)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect('equal',adjustable='box'); ax.set_xlabel('x1'); ax.set_ylabel('x2')
    ax.set_title(title); ax.grid(alpha=.13); ax.legend(loc='lower left', fontsize=9)
    plt.show()

plot_case(case_A2, 'Example A.2: projection onto feasible region')


# %% Notebook cell 15
case_A3_f1 = analyze_case([5,1], '例題 A.3: f1')
assert np.allclose(case_A3_f1['lambda'], [5/3,0,1/3], atol=1e-6)
assert np.allclose(case_A3_f1['x'], [3,1], atol=1e-6)
assert np.isclose(case_A3_f1['pval'], 2.0, atol=1e-6)
plot_case(case_A3_f1, 'Example A.3: f1 with two active constraints')


# %% Notebook cell 17
case_A3_f2 = analyze_case([1,1], '例題 A.3: f2')
plot_case(case_A3_f2, 'Example A.3: f2 (center inside feasible region)')
print('中心がすでに実行可能：', np.all(g([1,1]) <= 0))


# %% Notebook cell 19
def dual_value(lam, c):
    q = a0 + A @ np.asarray(c)
    return q @ np.asarray(lam) - 0.5 * np.asarray(lam) @ H @ np.asarray(lam)

# 例題A.2で λ=(t,0,0), t>=0 を動かす（双対実行可能）
t = np.linspace(0, 2.1, 250)
D = np.array([dual_value([z,0,0], [2,4]) for z in t])
plt.figure(figsize=(7,4))
plt.plot(t,D,label='Dual value D(t,0,0)')
plt.axhline(case_A2['pval'],linestyle='--',label='Primal optimum')
plt.scatter([1],[dual_value([1,0,0],[2,4])],zorder=3,label='Dual optimum t=1')
plt.xlabel('t (lambda1)'); plt.ylabel('objective value'); plt.title('Weak duality and equality at optimum')
plt.grid(alpha=.3); plt.legend(); plt.show()
assert np.max(D) <= case_A2['pval'] + 1e-4


# %% Notebook cell 21
primal_hessian = np.eye(2)
dual_hessian = -H
print('主問題ヘッセ行列の固有値:', np.linalg.eigvalsh(primal_hessian))
print('双対目的関数ヘッセ行列の固有値:', np.linalg.eigvalsh(dual_hessian))
print('H の階数:', np.linalg.matrix_rank(H))


# %% Notebook cell 23
c_custom = np.array([4.0, 0.0])  # ここを書き換える
custom = analyze_case(c_custom, '自主実験')
plot_case(custom, 'Custom convex quadratic program')
