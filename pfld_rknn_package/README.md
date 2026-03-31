# PFLD RKNN模型转换包

## 概述

本包包含将PFLD (Practical Facial Landmark Detector)模型转换为Rockchip RKNN格式所需的所有文件，适用于 RV1106等Rockchip NPU 平台。

**模型信息：**
- 输入：112x112 RGB 图像
- 输出：98 个人脸关键点 (196 个浮点值)
- 量化：INT8
- 目标平台：RV1106 (32-bit ARM)

## 文件结构

```
pfld_rknn_package/
├── models/
│   ├── pfld-sim.onnx           # ONNX模型 (简化版)
│   └── checkpoint_best.pth.tar # PyTorch 最佳模型
├── scripts/
│   └── onnx2rknn.py            # RKNN 转换脚本
├── calib_dataset/
│   └── calib_dataset.txt       # 校准数据集列表(50 张图片)
├── requirements.txt            # Python 依赖
└── README.md                   # 本说明文档
```

## 环境要求

### 系统要求
- **操作系统**: Linux 
- **Python**: 3.6 - 3.8
- **架构**: x86_64或aarch64

### 安装rknn-toolkit2

RKNN 工具包仅支持Linux 平台。在开始转换前，请确保已安装rknn-toolkit2。

**方法1: 使用预编译的wheel 包**
```bash
# 如果使用Rockchip 提供的 SDK
cd <rknn-toolkit2-path>
pip install rknn_toolkit2-*.whl
```

**方法 2: 从官方源安装**
```bash
# 添加 Rockchip软件源(如果有)
pip install rknn-toolkit2 --extra-index-url http://mirror.tuna.tsinghua.edu.cn/pypi/web/simple
```

**注意**: rknn-toolkit2 不在PyPI 上发布，需要从Rockchip官方或其他渠道获取。

### 安装其他依赖
```bash
pip install -r requirements.txt
```

## 转换步骤

### 步骤 1: 准备校准数据集

校准数据集文件`calib_dataset/calib_dataset.txt`已包含 50张测试图片的路径。

**重要**: 确保图片路径指向实际存在的图片文件。如果需要，请修改`calib_dataset.txt`中的路径。

校准图片应位于：
```
<PFLD-pytorch根目录>/data/test_data/imgs/
```

### 步骤 2: 运行转换脚本

进入脚本目录并运行转换：

```bash
cd scripts
python onnx2rknn.py
```

或使用自定义参数：

```bash
python onnx2rknn.py \
    --onnx_model ../models/pfld-sim.onnx \
    --rknn_model ../models/pfld_int8.rknn \
    --dataset ../calib_dataset/calib_dataset.txt \
    --do_quantization True
```

### 步骤3: 等待转换完成

转换过程包括：
1. 加载ONNX 模型
2. 解析模型结构
3. 使用校准数据进行 INT8量化
4. 优化模型
5. 导出RKNN文件

转换时间取决于硬件配置，通常需要 5-15 分钟。

### 步骤 4: 验证输出

转换成功后，将在`models/`目录下生成：
- `pfld_int8.rknn` - INT8 量化的RKNN 模型

## 模型性能参考

| 指标          | PyTorch | ONNX  | RKNN (INT8 预期) |
| ------------- | ------- | ----- | ---------------- |
| NME           | 6.63%   | 6.63% | ~7.0-7.5%        |
| 推理时间(CPU) | ~50ms   | 2.4ms | ~10ms (NPU)      |
| 模型大小      | ~3MB    | ~3MB  | ~1.5MB           |

## 在 RV1126 上使用RKNN 模型

### 部署步骤

1. 将`pfld_int8.rknn`复制到 RV1126开发板
2. 安装rknn-runtime 库
3. 使用以下代码加载模型：

```python
from rknn.api import RKNN

rknn = RKNN(verbose=False)
rknn.load_rknn('./pfld_int8.rknn')

# 推理
outputs = rknn.inference(inputs=[input_image])
landmarks = outputs[0].reshape(-1, 2)
```

### 输入预处理

```python
import cv2
import numpy as np

# 读取图像并预处理
img = cv2.resize(cropped_face, (112, 112))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32) / 255.0
img = np.transpose(img, (2, 0, 1))  # HWC to CHW
img = np.expand_dims(img, axis=0)   # Add batch dimension
```

## 常见问题

### Q1: 转换时出现"Load ONNX model failed"错误
**A**: 检查ONNX模型是否完整，可以使用以下命令验证：
```bash
python -c "import onnx; onnx.load_model('pfld-sim.onnx')"
```

### Q2: 量化后精度下降太多
**A**: 
1. 增加校准数据集的图片数量（建议 100-500 张）
2. 确保校准图片覆盖各种光照条件和姿态
3. 尝试关闭量化 (`--do_quantization False`)使用 FP16

### Q3: rknn-toolkit2 安装失败
**A**: 
- 确认Python 版本在 3.6-3.8 范围内
- 确认操作系统是 Linux
- 检查是否有兼容的glibc 版本

### Q4: 校准数据集路径问题
**A**: `calib_dataset.txt`中的路径是相对于当前工作目录的，请根据实际情况修改为绝对路径。

## 联系方式

如有问题，请查看 Rockchip官方文档或联系技术支持。

## 许可证

本模型基于 PFLD 项目，遵循原项目的许可协议。