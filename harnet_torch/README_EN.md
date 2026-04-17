# harnet-pytorch

`harnet_torch` is a small PyTorch package for HARNet.

It follows the public idea of the original TensorFlow HARNet and has been
implemented and checked under the same data and comparison protocol.

## Result Summary

We compared the PyTorch version with the original TensorFlow HARNet on the
test set. The differences are extremely small, so the two implementations can
be considered highly consistent.

In the `399006.SZ` comparison run, the test-set differences are:

- `MSE` difference: about `9.81e-16`
- `MAE` difference: about `2.86e-11`

The train and validation differences are also at the same tiny scale and can
be ignored in practice.

## Installation

From the repository root:

```bash
pip install -e .
```

## Usage

```python
from harnet_torch import HARNetConfig, HARNetDirect

model = HARNetDirect(HARNetConfig())
```

## Package Contents

- `HARNetConfig`
- `HARNetDirect`
- `HARNetDirectLegacy`
- `fit_har_baseline_coeffs`
- the low-level convolution helpers in `harnet_torch.layers`

## Notes

- `HARNetDirect` is the recommended version
- `HARNetDirectLegacy` is kept for historical comparison
- The package is a standalone, importable PyTorch implementation
