import json
import os
import re
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _notebooks():
    d = os.path.join(ROOT, "notebooks")
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".ipynb")] if os.path.isdir(d) else []


class TestRepositoryIntegrity(unittest.TestCase):
    def test_notebooks_are_valid_nbformat_json(self):
        nbs = _notebooks()
        if not nbs:
            self.skipTest("no notebook present")
        for p in nbs:
            nb = json.load(open(p, encoding="utf-8"))
            self.assertGreaterEqual(nb.get("nbformat", 0), 4, p)
            self.assertIsInstance(nb.get("cells"), list, p)
            self.assertTrue(any(c.get("cell_type") == "code" for c in nb["cells"]), p)

    def test_readme_relative_links_resolve(self):
        if not _notebooks():
            self.skipTest("no notebook present")
        text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        for target in re.findall(r"\]\(([^)#\s]+)\)", text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            self.assertTrue(os.path.exists(os.path.join(ROOT, target)), "broken link: " + target)

    def test_required_project_files_exist(self):
        for f in ("README.md", "LICENSE", "SECURITY.md", "requirements.txt", ".gitignore", "data/README.md"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, f)), f)

    def test_requirements_not_empty(self):
        lines = [l for l in open(os.path.join(ROOT, "requirements.txt")) if l.strip() and not l.startswith("#")]
        self.assertGreater(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
