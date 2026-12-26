"""Run with `python3 tests/test_cross_scan.py` from the repository root."""

import ast
import unittest
from pathlib import Path

import torch


def load_scan_classes():
    # Load the CPU scan classes without importing the optional CUDA extensions.
    source = Path(__file__).resolve().parents[1] / "classification/models/csms6s.py"
    names = ("CrossScan_1", "CrossScan_2", "CrossScan_3", "CrossScan_4")
    definitions = [
        node for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    return [namespace[name] for name in names]


class CrossScanTest(unittest.TestCase):
    def test_scan_order_and_gradient(self):
        scans = load_scan_classes()
        for height, width in ((3, 5), (4, 6), (4, 4), (7, 11)):
            x = torch.arange(2 * height * width, device="cpu", dtype=torch.double)
            x = (x.reshape(1, 2, height, width) / 16).requires_grad_()
            with torch.no_grad():
                rows = x.flatten(2).unsqueeze(1)
                cols = x.transpose(2, 3).flatten(2).unsqueeze(1)
                expected = (rows, cols, rows.flip(-1), cols.flip(-1))

            for scan, output in zip(scans, expected):
                with self.subTest(scan=scan.__name__, height=height, width=width):
                    torch.testing.assert_close(scan.apply(x), output, rtol=0, atol=0)
                    self.assertTrue(torch.autograd.gradcheck(scan.apply, (x,)))


if __name__ == "__main__":
    unittest.main()
