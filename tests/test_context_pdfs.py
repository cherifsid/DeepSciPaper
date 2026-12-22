import ast
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from typing import Any, Iterable
import unittest


def load_app_functions(*names):
    source = Path('app.py').read_text()
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    namespace = {'Path': Path, 're': re, 'Any': Any, 'Iterable': Iterable}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'app.py', 'exec'), namespace)
    return namespace


def upload(name, data):
    return SimpleNamespace(name=name, getvalue=lambda: data)


class SaveContextPdfsTests(unittest.TestCase):
    def setUp(self):
        self.save = load_app_functions('safe_slug', 'save_context_pdfs')['save_context_pdfs']
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'bib_pdf'

    def tearDown(self):
        self.tmp.cleanup()

    def test_saves_valid_pdfs(self):
        saved, rejected = self.save([upload('paper one.pdf', b'%PDF-1.7 a'), upload('b.pdf', b'%PDF-1.4 b')], self.dir)
        self.assertEqual([p.name for p in saved], ['paper_one.pdf', 'b.pdf'])
        self.assertEqual(rejected, [])
        self.assertEqual((self.dir / 'paper_one.pdf').read_bytes(), b'%PDF-1.7 a')

    def test_rejects_non_pdf_without_writing(self):
        saved, rejected = self.save([upload('fake.pdf', b'<html>')], self.dir)
        self.assertEqual((saved, rejected), ([], ['fake.pdf']))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_name_cannot_escape_target_dir(self):
        saved, _ = self.save([upload('../../evil.pdf', b'%PDF-1.7')], self.dir)
        self.assertEqual(saved[0].parent, self.dir)
        self.assertFalse((Path(self.tmp.name) / 'evil.pdf').exists())


if __name__ == '__main__':
    unittest.main()
