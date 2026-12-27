"""Offline public-version regression tests; no AstrBot or provider credentials."""
from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]

def extract_functions(path, names, ns):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == len(names), names
    code = compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec")
    exec(code, ns)
    return ns

class PublicReleaseTests(unittest.TestCase):
    def test_endpoint_requires_explicit_provider(self):
        ns = extract_functions(ROOT / "adapter/novelai_adapter.py", {"_endpoint_url"}, {"urlsplit": urlsplit})
        resolve = ns["_endpoint_url"]
        for missing in ("", None, "bogus", "ftp://example.com", "https://user:password@example.com", "https://example.com?token=example"):
            with self.subTest(missing=missing):
                with self.assertRaises(ValueError):
                    resolve(SimpleNamespace(base_url=missing))
        for value in ("https://api.example.com", "https://api.example.com/ai", "https://api.example.com/ai/generate-image"):
            self.assertEqual(resolve(SimpleNamespace(base_url=value)), "https://api.example.com/ai/generate-image")

    def test_public_persona_selection(self):
        ns = {"re": re, "Any": Any, "normalize_name_items": lambda v: v.split() if isinstance(v,str) else list(v or [])}
        tree = ast.parse((ROOT/"core/llm/tools.py").read_text())
        found = [n for n in tree.body if (
            isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_GENERIC_PORTRAIT_PATTERN" for t in n.targets)
        ) or isinstance(n, ast.FunctionDef) and n.name=="resolve_persona_selection"]
        assert len(found)==2
        exec(compile(ast.Module(body=found,type_ignores=[]),"persona_selection","exec"),ns)
        resolve = ns["resolve_persona_selection"]
        self.assertEqual(resolve({"subject":"self"}, {}, "portrait"), ([], None))
        self.assertEqual(resolve({"subject":"self"}, {"Example": object()}, "portrait"), (["Example"], None))
        self.assertIsNotNone(resolve({"subject":"self"}, {"A":object(),"B":object()}, "portrait")[1])
        self.assertEqual(resolve({"subject":"self","persona":"B"}, {"A":object(),"B":object()}, "portrait"), (["B"], None))
        self.assertEqual(resolve({"subject":"other"}, {"Example":object()}, "portrait"), ([], None))
        self.assertIsNotNone(resolve({"subject":"other","persona":"Example"}, {"Example":object()}, "portrait")[1])

    def test_no_preselected_provider_or_key_in_novelai_template(self):
        schema=json.loads((ROOT/"core/config/provider_templates.json").read_text())
        template=schema["novelai"]["items"]
        self.assertEqual(template["base_url"]["default"], "")
        self.assertEqual(template["api_keys"]["default"], [])

    def test_persona_reference_selection_does_not_depend_on_name_or_filename(self):
        ns = extract_functions(ROOT / "core/generation/reference_collector.py", {"filter_template_images_for_adapter"}, {"Any":Any})
        refs=[("Example","one.png"),("Example","two.png")]
        self.assertEqual(ns["filter_template_images_for_adapter"](refs,personas=["Example"],generator=SimpleNamespace()), refs)

if __name__ == "__main__":
    unittest.main()
