
# 项目环境安装指南

[English Version](install.md)

本指南提供了使用 Conda 和 Pip 安装所需依赖的说明，适用于 Python 3.11 环境。

---

## 1. 创建 Conda 环境

请确保您的系统已安装 Conda。如果尚未安装，请先下载并安装 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 [Anaconda](https://www.anaconda.com/)。  
运行以下命令创建名为 `TraffnetWithTSC311` 的 Conda 环境：

```bash
conda create -n TraffnetWithTSC311 python=3.11 -y
```

激活环境：

```bash
conda activate TraffnetWithTSC311
```

---

## 2. 安装 PyTorch 和 DGL

### **请选择 CPU 或 GPU 版本的安装方式，二者选其一即可：**

#### **安装 GPU 版本**

如果您的设备支持 GPU 并安装了合适的 CUDA 驱动，请选择以下命令安装 GPU 版本的 PyTorch 和 DGL。

1. 使用 Conda 安装：

```bash
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
```

```bash
conda install -c dglteam/label/cu118 dgl==2.2.1
```

2. 使用 Pip 安装：

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/cu118/repo.html
```

---

#### **安装 CPU 版本**

如果您的设备不支持 GPU，或不需要 GPU 加速，请选择以下命令安装 CPU 版本的 PyTorch 和 DGL。

1. 使用 Conda 安装：

```bash
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 cpuonly -c pytorch
```

```bash
conda install -c dglteam dgl==2.2.1
```

2. 使用 Pip 安装：

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
```

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/repo.html
```

---

## 3. 安装依赖

### **选项 1：使用 `requirements.txt` 文件**  
如果您有 `requirements.txt` 文件，可以使用以下命令安装项目依赖：

```bash
pip install -r requirements.txt
```

### **选项 2：没有 `requirements.txt` 文件时的直接安装方式**  
如果没有 `requirements.txt` 文件，您可以通过以下 `pip` 命令直接安装所有所需的依赖：

```bash
pip install tqdm==4.66.5 scikit-learn==1.5.2 pandas==2.2.3 numpy==1.24.3 scipy==1.10.1 matplotlib pillow==10.4.0 requests==2.32.3 urllib3==2.2.2 python-dateutil==2.9.0.post0 pytz==2024.2 pyyaml==6.0.1 joblib==1.4.2 platformdirs==3.10.0 psutil==5.9.0 pydantic==2.10.5 torchdata==0.7.0
```


---

## 4. 验证安装

运行以下命令以验证 PyTorch 和 DGL 是否正确安装：

```bash
python -c "import torch; print(torch.__version__)"
```

```bash
python -c "import dgl; print(dgl.__version__)"
```

---

## 注意事项

1. **安装方式选择**：  
   - **仅需安装 CPU 或 GPU 版本的 PyTorch 和 DGL，二者选其一即可**。
   - 如果您的设备不支持 GPU，或不需要 GPU 加速，请选择 CPU 版本安装。

2. **CUDA 版本选择**：  
   - 请确保 PyTorch 的 CUDA 版本与您的系统 CUDA 驱动兼容。
   - **PyTorch 的 CUDA 版本可以低于但不能高于系统的 CUDA 驱动版本。**

3. **DGL 对 Windows 系统的支持**：  
   - 自 **2024 年 6 月 27 日起**，DGL 停止提供适用于 Windows 和 MacOS 的预编译包。对于 Windows 系统，DGL 的最新可用版本为 **2.2.1**，仅支持 PyTorch 2.1.x。如果需要使用更高版本，请从源码安装 DGL。

4. **如何检查 CUDA 驱动版本**：  
   - 使用以下命令检查您的系统 CUDA 驱动版本：  
     ```bash
     nvidia-smi
     ```

5. **参考官方文档**：  
   - 有关 PyTorch 和 DGL 的更多信息，请参考以下链接：  
     - [PyTorch 官方文档](https://pytorch.org/)  
     - [DGL 官方文档](https://www.dgl.ai/)
