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
    namespace = {'Path': Path, 're': re, 'Any': Any, 'Iterable': Iterable, 'json': __import__('json')}
    # app.py uses postponed annotations (RuntimePaths etc. are not needed here)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'app.py', 'exec', flags=__import__('__future__').annotations.compiler_flag), namespace)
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


class FakeResearcher:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.cfg = SimpleNamespace(doc_path='./my-docs')

    async def conduct_research(self):
        raise ValueError('🤷 Failed to load any documents!')


class HybridResearchTests(unittest.TestCase):
    def setUp(self):
        import sys
        self.ns = load_app_functions('create_researcher', 'run_gpt_researcher')
        self.ns.update(build_research_role_prompt=lambda: 'role', effective_retriever=lambda s: 'arxiv',
                       require_runtime_modules=lambda s: None, configure_runtime_env=lambda s: None)
        self.orig = sys.modules.get('gpt_researcher')
        sys.modules['gpt_researcher'] = SimpleNamespace(GPTResearcher=FakeResearcher)

    def tearDown(self):
        import sys
        if self.orig is None:
            sys.modules.pop('gpt_researcher', None)
        else:
            sys.modules['gpt_researcher'] = self.orig

    def test_attached_pdfs_switch_to_hybrid_with_exact_files(self):
        r = self.ns['create_researcher']('q', 'research_report', {}, context_pdfs=[Path('/c/a.pdf'), Path('/c/b.pdf')])
        self.assertEqual(r.kwargs['report_source'], 'hybrid')
        self.assertEqual(r.cfg.doc_path, ['/c/a.pdf', '/c/b.pdf'])

    def test_without_pdfs_research_is_unchanged(self):
        r = self.ns['create_researcher']('q', 'research_report', {})
        self.assertNotIn('report_source', r.kwargs)
        self.assertEqual(r.cfg.doc_path, './my-docs')

    def test_unreadable_pdfs_give_explicit_error(self):
        import asyncio
        settings = {'backend': 'Local Ollama'}
        with self.assertRaisesRegex(RuntimeError, 'No text could be extracted'):
            asyncio.run(self.ns['run_gpt_researcher']('q', 'research_report', settings, None,
                                                      context_pdfs=[Path('/c/scan.pdf')]))
        with self.assertRaises(ValueError):
            asyncio.run(self.ns['run_gpt_researcher']('q', 'research_report', settings, None))


if __name__ == '__main__':
    unittest.main()
