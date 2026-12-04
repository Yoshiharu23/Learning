#!/usr/bin/env python3
"""実験記録と図・PythonコードからGitHub Pages向けの1ページを生成する。"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {'math': '数学', 'ml': '機械学習', 'projects': 'プロジェクト', 'software': 'ソフトウェア開発'}
REPO = 'https://github.com/Yoshiharu23/Learning'


def escape(value):
    return html.escape(str(value), quote=True)


def local_file(relative):
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError(f'Use a repository-relative path without traversal: {relative}')
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f'Invalid source file: {relative}')
    return path


def load_records():
    data = json.loads((ROOT / 'site/experiments.json').read_text(encoding='utf-8'))
    records = data['experiments']
    slugs = [r['slug'] for r in records]
    if len(slugs) != len(set(slugs)):
        raise ValueError('Duplicate experiment slug')
    for record in records:
        if not re.fullmatch(r'[a-z][a-z0-9-]*', record['slug']):
            raise ValueError('Experiment slug must use lowercase letters, numbers and hyphens')
        if record['category'] not in CATEGORIES:
            raise ValueError('Unknown category')
        local_file(record['report'])
        for path in record.get('code', []) + record.get('notebooks', []):
            local_file(path)
        for figure in record.get('figures', []):
            local_file(figure['path'])
        if any(len(row) != len(record['results']['columns']) for row in record['results']['rows']):
            raise ValueError('Result table column mismatch')
    notebooks = {p.relative_to(ROOT).as_posix() for p in ROOT.glob('**/notebooks/*.ipynb')}
    covered = {p for r in records for p in r.get('notebooks', [])}
    if notebooks != covered:
        raise ValueError(f'Notebook coverage differs: {notebooks ^ covered}')
    return data


def repo_link(path, ref):
    return f'{REPO}/blob/{quote(ref, safe="")}/{quote(path, safe="/")}'


def render_record(record, output, ref):
    slug = record['slug']
    links = []
    for index, path in enumerate(record.get('code', []), 1):
        relative = 'code/' + path
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_file(path), target)
        label = 'Pythonコード' if len(record['code']) == 1 else Path(path).stem
        links.append(f'<a class="code-link" href="{escape(relative)}" download>{escape(label)}</a>')
    if record.get('source_directory'):
        links.append(f'<a class="code-link" href="{escape(REPO + "/tree/" + quote(ref, safe="") + "/" + record["source_directory"])}">実装コード</a>')
    links.append(f'<a href="{escape(repo_link(record["report"], ref))}">詳しい記録・実行方法</a>')
    for index, path in enumerate(record.get('notebooks', []), 1):
        label = '元Notebook' if len(record['notebooks']) == 1 else f'元Notebook {index}'
        links.append(f'<a class="reference-link" href="{escape(repo_link(path, ref))}">{label}</a>')
    images = []
    for figure in record.get('figures', []):
        relative = 'media/' + figure['path']
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_file(figure['path']), target)
        images.append(f'<figure><a href="{escape(relative)}"><img src="{escape(relative)}" alt="{escape(figure["alt"])}" loading="lazy" width="1200" height="700"></a><figcaption>{escape(figure["caption"])}</figcaption></figure>')
    columns = ''.join(f'<th scope="col">{escape(value)}</th>' for value in record['results']['columns'])
    rows = ''.join('<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in row) + '</tr>' for row in record['results']['rows'])
    methods = ''.join(f'<li>{escape(value)}</li>' for value in record['method'])
    discussion = ''.join(f'<p>{escape(value)}</p>' for value in record['discussion'])
    return f'''<article class="experiment" id="{escape(slug)}" data-category="{escape(record['category'])}">
  <header class="experiment-heading"><div><p class="category">{CATEGORIES[record['category']]} <span>{escape(record['evidence'])}</span></p><h2>{escape(record['title'])}</h2></div><a class="permalink" href="#{escape(slug)}" aria-label="{escape(record['title'])}へのリンク">#</a></header>
  <p class="experiment-summary">{escape(record['summary'])}</p>
  <p class="finding"><span>主な結果</span>{escape(record['finding'])}</p>
  <details><summary>実験の内容・結果・考察を読む</summary><div class="experiment-body">
    <h3>目的</h3><p>{escape(record['purpose'])}</p>
    <h3>方法・条件</h3><ul>{methods}</ul>
    <h3>結果</h3><div class="table-scroll" tabindex="0" role="region" aria-label="{escape(record['title'])}の結果表"><table><thead><tr>{columns}</tr></thead><tbody>{rows}</tbody></table></div>
    {''.join(images)}
    <h3>考察・残った課題</h3>{discussion}
    <p class="provenance">出典：{escape(record['provenance'])}</p>
    <nav class="record-links" aria-label="{escape(record['title'])}のコードと資料">{''.join(links)}</nav>
  </div></details>
</article>'''


def build(output=None, ref='main'):
    data = load_records()
    output = output or ROOT / '_site'
    output = output.resolve()
    if output != ROOT / '_site':
        raise ValueError('Output must be the repository _site directory')
    if output.exists():
        if not (output / '.learning-generated').exists():
            raise ValueError('Refusing to replace a directory not generated by this script')
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / '.learning-generated').touch()
    records = data['experiments']
    content = '\n'.join(render_record(r, output, ref) for r in records)
    navigation = ''.join(f'<a href="#{escape(r["slug"])}" data-nav="{escape(r["slug"])}">{escape(r["title"])}</a>' for r in records)
    filters = '<button type="button" class="filter active" data-filter="all" aria-pressed="true">すべて</button>' + ''.join(f'<button type="button" class="filter" data-filter="{key}" aria-pressed="false">{label}</button>' for key, label in CATEGORIES.items())
    template = (ROOT / 'site/template.html').read_text(encoding='utf-8')
    values = {'CONTENT': content, 'NAVIGATION': navigation, 'FILTERS': filters, 'COUNT': str(len(records)), 'PYTHON_COUNT': str(sum(len(r.get('code', [])) for r in records)), 'UPDATED': escape(data['updated'])}
    for key, value in values.items():
        template = template.replace('{{' + key + '}}', value)
    (output / 'index.html').write_text(template, encoding='utf-8')
    for name in ['style.css', 'app.js']:
        shutil.copyfile(ROOT / 'site' / name, output / name)
    (output / '.nojekyll').touch()
    print(f'Built {len(records)} records, {values["PYTHON_COUNT"]} Python files: {output}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='main', help='GitHubへの参照リンクで使うブランチまたはコミット')
    args = parser.parse_args()
    build(ref=args.ref)
