import unittest
import torch
from model_context_mirt import ContextMIRT_SparseDIF

class TestDIF(unittest.TestCase):
    def test_dif_detection(self):
        model = ContextMIRT_SparseDIF(40, 3, 6)
        with torch.no_grad():
            model.gamma.zero_()
            model.gamma[5, 1] = 0.45
            model.gamma[12, 3] = -0.38
        detected = model.detect_dif(threshold=0.05)
        self.assertEqual(len(detected), 2)
        detected_items = [d["item_index"] for d in detected]
        self.assertIn(5, detected_items)
        self.assertIn(12, detected_items)

if __name__ == '__main__':
    unittest.main()
