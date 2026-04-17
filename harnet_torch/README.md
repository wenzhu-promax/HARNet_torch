# harnet-pytorch

`harnet_torch` 是我们整理出来的一个 PyTorch 版 HARNet 小包。

它参考了原版 TensorFlow HARNet 的公开思路，并在同一份数据和对照口径下完成了实现与验证。

## 结果说明

我们已经在测试集上把 PyTorch 版本和原版 TensorFlow HARNet 做过对照，差异极小，可以认为已经对齐到很高的一致性。

在 `399006.SZ` 的对照实验里，测试集差异为：

- `MSE` 差异约 `9.81e-16`
- `MAE` 差异约 `2.86e-11`

训练集和验证集上的差异也都在同一量级，基本可以忽略。

## 安装

在项目根目录运行：

```bash
pip install -e .
```

## 使用

```python
from harnet_torch import HARNetConfig, HARNetDirect

model = HARNetDirect(HARNetConfig())
```

## 包内容

- `HARNetConfig`
- `HARNetDirect`
- `HARNetDirectLegacy`
- `fit_har_baseline_coeffs`
- `harnet_torch.layers` 中的基础卷积工具

## 说明

- `HARNetDirect` 是当前推荐使用的版本
- `HARNetDirectLegacy` 保留作历史对照
- 这个包是独立可导入的 PyTorch 实现
