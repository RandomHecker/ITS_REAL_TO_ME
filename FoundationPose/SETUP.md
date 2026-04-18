# FoundationPose on Python 3.10 + PyTorch 2.6 Setup Notes

這份文件記錄了將 **FoundationPose** 從官方偏舊的環境（Python 3.9、PyTorch 2.0.0 + CUDA 11.8）遷移到 **Python 3.10 + PyTorch 2.6.0 + CUDA 11.8** 的實際安裝流程、修改點、驗證方法與常見錯誤。

這份紀錄的目標不是保證所有機器都能一次成功，而是把這次已經驗證可行的路線完整保存下來，避免之後重灌或換機時重踩同樣的坑。

---

## 1. 目標環境

本次成功驗證的核心版本如下：

* OS: Ubuntu 20.04 / ROS Noetic 環境
* Python: 3.10
* CUDA toolkit: 11.8
* PyTorch: 2.6.0+cu118
* torchvision: 0.21.0+cu118
* torchaudio: 2.6.0
* FoundationPose: NVlabs/FoundationPose open-source repo

重點結論：

* `Python 3.10 + torch 2.6.0` **可以讓 FoundationPose 在此環境運行**
* 需要修改部分原始碼與 build 設定
* 最關鍵的修改點在：

  * `bundlesdf/mycuda/common.cu`
  * `bundlesdf/mycuda/setup.py`

---

## 2. 為什麼需要這份調整

FoundationPose 官方 repo 的環境鎖得很舊，主要是：

* Python 3.9
* torch 2.0.0+cu118
* torchvision 0.15.1+cu118
* torchaudio 2.0.1+cu118

但如果要和較新的工具整合，例如：

* SAM2（官方建議 Python >= 3.10，PyTorch >= 2.5.1）
* 新版 YOLO / 其他較新的 vision stack

那就需要把 FoundationPose 嘗試搬到較新的底座上。

這份文件紀錄的就是這條遷移路線。

---

## 3. 建立 conda 環境

```bash
conda create -n foundationpose python=3.10
conda activate foundationpose
```

安裝 PyTorch 2.6.0 + CUDA 11.8：

```bash
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

建議先確認：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

預期看到類似：

```bash
2.6.0+cu118 11.8 True
```

---

## 4. 安裝基本 Python 套件

可先安裝 FoundationPose 原始 requirements 中的大部分一般套件。

這次實測有成功安裝的常用套件包含：

* numpy
* scipy
* scikit-image
* scikit-learn
* h5py
* numba
* pybind11
* opencv-python
* opencv-contrib-python
* open3d
* trimesh
* pyrender
* imageio
* meshcat
* omegaconf
* timm
* albumentations
* pycocotools
* kornia
* einops
* fvcore
* warp-lang
* 等等

若直接以 pip 安裝 requirements 後成功，不必特別拆分。

---

## 5. 安裝 Eigen

FoundationPose 的編譯過程會用到 Eigen。

```bash
conda install -c conda-forge eigen=3.4.0
export CMAKE_PREFIX_PATH="$CONDA_PREFIX:$CMAKE_PREFIX_PATH"
```

---

## 6. 重新編譯 mycpp

### 6.1 重要：避免錯用 ROS 系統的 pybind11

在 ROS Noetic 環境下，`cmake` 可能會抓到系統裡的 pybind11（例如 `/opt/ros/noetic/include`），而不是 conda env 裡安裝的版本。

先確認 pybind11 的 cmake 路徑：

```bash
python -c "import pybind11; print(pybind11.get_cmake_dir())"
```

這次實際使用的是：

```bash
/home/hsuanhao/.conda/envs/foundationpose/lib/python3.10/site-packages/pybind11/share/cmake/pybind11
```

### 6.2 編譯 mycpp

```bash
cd FoundationPose/mycpp
rm -rf build
mkdir build
cd build

export CMAKE_PREFIX_PATH="/home/hsuanhao/.conda/envs/foundationpose/lib/python3.10/site-packages/pybind11/share/cmake/pybind11:$CONDA_PREFIX:$CMAKE_PREFIX_PATH"

cmake ..
make -j16
```

成功時會看到類似：

```bash
Found pybind11: /home/hsuanhao/.conda/envs/foundationpose/lib/python3.10/site-packages/pybind11/include
[100%] Built target mycpp
```

### 6.3 mycpp 警告

編譯時可能看到 `printf("%d")` 對 `size_t` 的 warning，例如：

* `poses_in.size()`
* `poses_out.size()`

這些目前只是 warning，**不影響編譯成功**。

---

## 7. 修補並編譯 bundlesdf/mycuda

這是整個遷移最關鍵的一步。

### 7.1 問題一：PyTorch 新版 API 不相容

在 `torch 2.6` 下，原本的 `common.cu` 會出現類似錯誤：

* `no suitable conversion function from const at::DeprecatedTypeProperties to c10::ScalarType exists`

原因是舊版寫法使用了 `.type()`，但新版 `AT_DISPATCH_FLOATING_TYPES(...)` 需要的是 `scalar_type()`。

### 7.2 修改 `common.cu`

檔案位置：

```bash
FoundationPose/bundlesdf/mycuda/common.cu
```

把以下三處從 `.type()` 改成 `.scalar_type()`：

#### 修改前

```cpp
AT_DISPATCH_FLOATING_TYPES(z_in_out.type(), "sample_rays_uniform_occupied_voxels_kernel", ([&]
AT_DISPATCH_FLOATING_TYPES(depth_in_out.type(), "postprocessOctreeRayTracingKernel", ([&]
AT_DISPATCH_FLOATING_TYPES(V.type(), "rayColorToTextureImageKernel", ([&]
```

#### 修改後

```cpp
AT_DISPATCH_FLOATING_TYPES(z_in_out.scalar_type(), "sample_rays_uniform_occupied_voxels_kernel", ([&]
AT_DISPATCH_FLOATING_TYPES(depth_in_out.scalar_type(), "postprocessOctreeRayTracingKernel", ([&]
AT_DISPATCH_FLOATING_TYPES(V.scalar_type(), "rayColorToTextureImageKernel", ([&]
```

### 7.3 問題二：PyTorch 2.6 要求 C++17

如果繼續編譯，會再看到類似錯誤：

```txt
#error You need C++17 to compile PyTorch
#error C++17 or later compatible compiler is required to use PyTorch.
```

原因是 `bundlesdf/mycuda/setup.py` 還在用 `-std=c++14`。

### 7.4 修改 `setup.py`

檔案位置：

```bash
FoundationPose/bundlesdf/mycuda/setup.py
```

把所有 `c++14` 改成 `c++17`。

可直接用：

```bash
cd FoundationPose/bundlesdf/mycuda
cp setup.py setup.py.bak
sed -i 's/c++14/c++17/g' setup.py
```

### 7.5 編譯 mycuda

```bash
cd FoundationPose/bundlesdf/mycuda
export TORCH_CUDA_ARCH_LIST="8.9"
rm -rf build *.so *.egg-info
python -m pip install -e . --no-build-isolation
```

> 如果 GPU 不是 RTX 40 系列，`TORCH_CUDA_ARCH_LIST` 要改成對應架構。

成功時會看到：

```bash
Successfully built common
Successfully installed common-0.0.0
```

---

## 8. 安裝 nvdiffrast

直接安裝可能失敗，錯誤訊息通常會要求使用 `--no-build-isolation`。

正確安裝方式：

```bash
python -m pip install --no-cache-dir --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

如果想方便除錯，也可先 clone 再安裝：

```bash
git clone https://github.com/NVlabs/nvdiffrast.git
cd nvdiffrast
python -m pip install --no-build-isolation -e .
```

---

## 9. 安裝 PyTorch3D

### 9.1 為什麼需要 PyTorch3D

即使不先考慮 Kaolin，`FoundationPose/Utils.py` 仍會直接 import：

* `pytorch3d.transforms`
* `pytorch3d.renderer`
* `pytorch3d.structures`

所以 **PyTorch3D 不能跳過**。

### 9.2 安裝方式

直接從 source build：

```bash
cd FoundationPose
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
python -m pip install --no-build-isolation -e .
```

如果缺 `iopath`，可另外補：

```bash
python -m pip install iopath
```

### 9.3 驗證

```bash
python - <<'PY'
import torch
import pytorch3d
from pytorch3d.transforms import so3_log_map
print("torch:", torch.__version__)
print("pytorch3d import ok")
PY
```

---

## 10. Kaolin

這次成功跑 demo 的過程中，**沒有優先安裝 Kaolin**。

原因：

* FoundationPose demo 在這次流程中，先被 `PyTorch3D` 與 `warp` 卡住
* Kaolin 屬於 optional / model-free 路線可能較需要的依賴

因此建議：

* 先不要急著裝 Kaolin
* 先確保 demo 跑通
* 真正需要 model-free 或其他依賴時再評估

---

## 11. Smoke test

在 FoundationPose 根目錄下做基本測試：

```bash
cd FoundationPose
python - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "avail:", torch.cuda.is_available())

import cv2, numpy, trimesh, open3d, pyrender
print("basic deps ok")

import sys
sys.path.append(".")
import Utils
print("Utils ok")
PY
```

成功時應看到：

* torch 版本正常
* `basic deps ok`
* `Utils ok`

---

## 12. 下載 demo 所需資料

直接跑 `python run_demo.py` 前，必須先準備：

* pretrained weights
* demo_data
* mesh file

若沒下載完整，可能會看到類似：

```txt
ValueError: string is not a file: ...
```

這不是環境問題，而是 demo 輸入資料未準備好。

---

## 13. 驗證 demo

資料下載完整後，可直接在 FoundationPose 根目錄：

```bash
python run_demo.py
```

成功啟動時，通常可以看到：

* 載入 pretrained score / refine model
* `estimator initialization done`
* `register()` 成功
* 後續進入 `track_one()`
