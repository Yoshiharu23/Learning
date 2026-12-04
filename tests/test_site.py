import ast
import importlib.util
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_site', ROOT / 'scripts/build_site.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        for attr in ('src', 'href'):
            if attr in values:
                self.links.append(values[attr])
        if tag == 'img':
            self.images.append(values)


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = builder.load_records()
        cls.output = builder.build(ref='feature/learning-github-pages')
        cls.document = Document()
        cls.document.feed((cls.output / 'index.html').read_text())

    def test_all_archived_notebooks_have_python_and_record(self):
        pairs = {}
        for record in self.data['experiments']:
            for notebook in record['notebooks']:
                source = Path(notebook)
                python = (source.parent.parent / 'experiments' / (source.stem + '.py')).as_posix()
                self.assertIn(python, record['code'])
                pairs[notebook] = python
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.glob('**/notebooks/*.ipynb')}
        self.assertEqual(actual, set(pairs))

    def test_python_sources_compile_without_notebook_magics(self):
        for record in self.data['experiments']:
            for path in record['code']:
                with self.subTest(path=path):
                    text = (ROOT / path).read_text()
                    ast.parse(text)
                    self.assertNotIn('get_ipython()', text)
                    self.assertTrue(all(not line.lstrip().startswith(('!', '%')) for line in text.splitlines()))

    def test_downloads_match_primary_python_sources(self):
        for record in self.data['experiments']:
            for path in record['code']:
                self.assertEqual((ROOT / path).read_bytes(), (self.output / 'code' / path).read_bytes())

    def test_anchors_and_local_files_exist(self):
        self.assertEqual(len(self.document.ids), len(set(self.document.ids)))
        for link in self.document.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                continue
            if parts.path:
                path = self.output / unquote(parts.path)
                self.assertTrue(path.is_file(), link)
            if parts.fragment and not parts.path:
                self.assertIn(unquote(parts.fragment), self.document.ids, link)

    def test_images_have_accessible_text_and_no_missing_files(self):
        self.assertTrue(self.document.images)
        for image in self.document.images:
            self.assertTrue(image.get('alt', '').strip())
            self.assertTrue((self.output / image['src']).is_file())

    def test_sources_do_not_publish_notebooks_or_development_files(self):
        self.assertFalse(list(self.output.rglob('*.ipynb')))
        self.assertFalse((self.output / '.git').exists())
        self.assertFalse((self.output / '.env').exists())

    def test_world_model_distinguishes_reported_values(self):
        world = next(record for record in self.data['experiments'] if record['slug'] == 'world-model')
        summary = json.loads((ROOT / 'projects/world-model-2025/results/summary.json').read_text())
        self.assertEqual(world['results']['rows'][0][1], str(summary['evaluation']['video_count']))
        self.assertIn('元資料の報告値', world['evidence'])
        self.assertTrue(any('定義が異なり' in item for item in world['discussion']))


if __name__ == '__main__':
    unittest.main()
