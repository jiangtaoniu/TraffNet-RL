

# Project Environment Setup Guide

[中文版本 (Chinese)](install_zh.md)

This guide provides instructions for installing dependencies using Conda and Pip for Python 3.11.

---

## 1. Create a Conda Environment

Ensure that Conda is installed. If not, download and install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/).  
Run the following command to create a Conda environment named `TraffnetWithTSC311`:

```bash
conda create -n TraffnetWithTSC311 python=3.11 -y
```

Activate the environment:

```bash
conda activate TraffnetWithTSC311
```

---

## 2. Install PyTorch and DGL

### **Choose either CPU or GPU version, not both:**

#### **Install GPU Version**

If your device supports GPU and has the appropriate CUDA driver, use the following commands to install the GPU version of PyTorch and DGL.

1. Using Conda:

```bash
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
```

```bash
conda install -c dglteam/label/cu118 dgl==2.2.1
```

2. Using Pip:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/cu118/repo.html
```

---

#### **Install CPU Version**

If your device does not support GPU or GPU acceleration is not needed, use the following commands to install the CPU version of PyTorch and DGL.

1. Using Conda:

```bash
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 cpuonly -c pytorch
```

```bash
conda install -c dglteam dgl==2.2.1
```

2. Using Pip:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
```

```bash
pip install dgl==2.2.1 -f https://data.dgl.ai/wheels/repo.html
```

---

## 3. Install Dependencies

### **Option 1: Using `requirements.txt` File**  
If you have a `requirements.txt` file, you can install the dependencies with the following command:

```bash
pip install -r requirements.txt
```

### **Option 2: Directly Install Dependencies Without `requirements.txt`**  
If you don't have a `requirements.txt` file, you can install the required dependencies directly using the following `pip` command:

```bash
pip install tqdm==4.66.5 scikit-learn==1.5.2 pandas==2.2.3 numpy==1.24.3 scipy==1.10.1 matplotlib pillow==10.4.0 requests==2.32.3 urllib3==2.2.2 python-dateutil==2.9.0.post0 pytz==2024.2 pyyaml==6.0.1 joblib==1.4.2 platformdirs==3.10.0 psutil==5.9.0 pydantic==2.10.5 torchdata==0.7.0
```

---

## 4. Verify Installation

Verify that PyTorch and DGL are installed correctly by running the following commands:

```bash
python -c "import torch; print(torch.__version__)"
```

```bash
python -c "import dgl; print(dgl.__version__)"
```

---

## Notes

1. **Choose Installation Option**:
    - Install **either the CPU or GPU version** of PyTorch and DGL, not both.
    - If your device does not support GPU or GPU acceleration is unnecessary, install the CPU version.

2. **CUDA Version Compatibility**:
    - Ensure that the CUDA version of PyTorch is compatible with your system's CUDA driver.
    - **The CUDA version of PyTorch can be lower but not higher than your system's CUDA driver version.**

3. **DGL Windows Support**:
    - Since **June 27, 2024**, DGL has stopped providing pre-built packages for Windows and MacOS. The latest available version for Windows is **2.2.1**, which only supports PyTorch 2.1.x. If you need to use a newer version of DGL, please install it from source.

4. **Check CUDA Driver Version**:
    - To check your system's CUDA driver version, run:
      ```bash
      nvidia-smi
      ```

5. **Official Documentation**:
    - For more details on PyTorch and DGL, refer to the following official documentation:
      - [PyTorch Official Documentation](https://pytorch.org/)
      - [DGL Official Documentation](https://www.dgl.ai/)

