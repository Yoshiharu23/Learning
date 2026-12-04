#!/usr/bin/env python3
"""既存Notebookを初回移行する。移行後は.pyを直接編集する。"""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def destination(notebook):
    return notebook.parent.parent / 'experiments' / (notebook.stem + '.py')


def convert(notebook):
    data = json.loads(notebook.read_text(encoding='utf-8'))
    source = notebook.relative_to(ROOT).as_posix()
    header = f'''# -*- coding: utf-8 -*-
"""{notebook.stem}

初回移行元: {source}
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
    str(_LearningPath(__file__).resolve().parents[1] / 'results' / '{notebook.stem}')
))
_learning_output.mkdir(parents=True, exist_ok=True)
_learning_figure_count = 0
_learning_original_show = _learning_plt.show

def _learning_save_figures(*args, **kwargs):
    global _learning_figure_count
    for _number in _learning_plt.get_fignums():
        _learning_figure_count += 1
        _learning_plt.figure(_number).savefig(
            _learning_output / f'figure-{{_learning_figure_count:02d}}.png',
            dpi=120, bbox_inches='tight'
        )
    if _learning_os.environ.get('LEARNING_SHOW_PLOTS') == '1':
        _learning_original_show(*args, **kwargs)
    else:
        _learning_plt.close('all')

_learning_plt.show = _learning_save_figures
'''
    if source.startswith('projects/world-model-2025/'):
        header += '''
# 元のGPU実験のスナップショット。依存・データ・パスの確認はREPRODUCIBILITY.mdを参照。
# Notebookが暗黙に提供していた表示関数を、Pythonでは標準出力へ置き換える。
def display(value):
    print(value.to_string() if hasattr(value, 'to_string') else value)
'''
    sections = [header]
    for index, cell in enumerate(data['cells'], 1):
        if cell['cell_type'] != 'code':
            continue
        lines = []
        for line in ''.join(cell['source']).splitlines():
            stripped = line.lstrip()
            if stripped.startswith(('!', '%')):
                # 自動インストールとNotebook専用の表示指定は実行しない。
                lines.append('# Notebook-only: ' + line)
            else:
                lines.append(line)
        sections.append(f'\n\n# %% Notebook cell {index}\n' + '\n'.join(lines))
    result = '\n'.join(sections).rstrip() + '\n'
    ast.parse(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true', help='既存のPython編集内容を元Notebookで上書きする')
    args = parser.parse_args()
    for notebook in sorted(ROOT.glob('**/notebooks/*.ipynb')):
        target = destination(notebook)
        if target.exists() and not args.overwrite:
            print('Keep edited Python:', target.relative_to(ROOT))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(convert(notebook), encoding='utf-8')
        print('Exported:', target.relative_to(ROOT))


if __name__ == '__main__':
    main()
