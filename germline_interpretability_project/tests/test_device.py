"""Reproduce index-free CUDA device failures without requiring a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
from germline_ablation.utils.device import resolve_device


class Device:
    def __init__(self, name, index=None):
        parts = name.split(":")
        self.type = parts[0]
        self.index = int(parts[1]) if len(parts) > 1 else index


class DeviceChecks(unittest.TestCase):
    def fake_torch(self, available=True, current=0):
        def set_device(index):
            # Reproduce the API requirement from the reported traceback.
            if not isinstance(index, int):
                raise ValueError("set_device needs an explicit index")
        return SimpleNamespace(device=Device, cuda=SimpleNamespace(
            is_available=Mock(return_value=available),
            current_device=Mock(return_value=current),
            set_device=Mock(side_effect=set_device),
        ))

    def test_auto_cuda_uses_a_concrete_current_index(self):
        fake = self.fake_torch(current=1)
        with patch.dict("sys.modules", {"torch": fake}):
            result = resolve_device("auto")
        self.assertEqual((result.type, result.index), ("cuda", 1))
        fake.cuda.set_device.assert_called_once_with(1)

    def test_bare_cuda_uses_current_index(self):
        fake = self.fake_torch(current=2)
        with patch.dict("sys.modules", {"torch": fake}):
            result = resolve_device("cuda")
        self.assertEqual(result.index, 2)
        fake.cuda.set_device.assert_called_once_with(2)

    def test_explicit_cuda_indices_are_preserved(self):
        for index in (0, 3):
            fake = self.fake_torch(current=2)
            with self.subTest(index=index), patch.dict("sys.modules", {"torch": fake}):
                result = resolve_device(f"cuda:{index}")
            self.assertEqual(result.index, index)
            fake.cuda.current_device.assert_not_called()
            fake.cuda.set_device.assert_called_once_with(index)

    def test_cpu_and_auto_without_cuda_never_activate_gpu(self):
        for requested in ("cpu", "auto"):
            fake = self.fake_torch(available=False)
            with self.subTest(requested=requested), patch.dict("sys.modules", {"torch": fake}):
                result = resolve_device(requested)
            self.assertEqual(result.type, "cpu")
            fake.cuda.current_device.assert_not_called()
            fake.cuda.set_device.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
