# SPDX-License-Identifier: MIT
# Check 6 of runtime_pin.py: the course's site holds no runtime file, with one exception for the
# course's own MIT licence text. python3 -B -m unittest discover -s tests -p 'test_*.py'
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import runtime_pin  # noqa: E402

MIT = b'MIT License\n\nThe text of the licence.\n'


def rows(*pages):
    return {'pages': [(path, len(data), sha256(data).hexdigest(), kind) for path, data, kind in pages], 'sources': []}


class Site(unittest.TestCase):
    def run_check(self, files, listed):
        with tempfile.TemporaryDirectory() as root:
            for name, data in files.items():
                (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(root) / name).write_bytes(data)
            runtime_pin.check_site(listed, root)

    def test_the_course_licence_may_be_the_runtime_mit_text_as_licence_and_notice(self):
        self.run_check({'LICENSE.txt': MIT, 'index.html': b'<p>course</p>'},
                       rows(('licences/MIT.txt', MIT, 'licence'), ('licences/linux/MIT.txt', MIT, 'notice')))

    def test_another_file_with_those_bytes_fails(self):
        with self.assertRaisesRegex(ValueError, r'copy\.txt: same bytes as the runtime\'s licences/MIT\.txt'):
            self.run_check({'copy.txt': MIT}, rows(('licences/MIT.txt', MIT, 'licence')))

    def test_a_row_that_is_not_named_fails_also_beside_an_allowed_one(self):
        with self.assertRaisesRegex(ValueError, r'LICENSE\.txt: same bytes as .*worker\.mjs \(page row\)'):
            self.run_check({'LICENSE.txt': MIT}, rows(('licences/MIT.txt', MIT, 'licence'), ('worker.mjs', MIT, 'page')))

    def test_a_runtime_file_on_the_site_fails(self):
        with self.assertRaisesRegex(ValueError, r'app/worker\.mjs: same bytes'):
            self.run_check({'app/worker.mjs': b'export {}'}, rows(('worker.mjs', b'export {}', 'page')))


if __name__ == '__main__':
    unittest.main()
