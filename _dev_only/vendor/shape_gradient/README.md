# shape_gradient

Windows x64 的独立 Python 梯度模板匹配扩展。把 `shape_gradient.cp312-win_amd64.pyd` 和 `opencv_world4130.dll` 放在 Python 可以导入扩展的同一目录。调用端使用 64 位 CPython 3.12 和 NumPy。

## 调用

```python
import cv2
from shape_gradient import GradientMatcher

reference = cv2.imread("template.png")
scene = cv2.imread("scene.png")
with GradientMatcher(backend="scalar") as matcher:
    matcher.add_template(reference)  # 也可传 roi=(x, y, w, h) 和 mask=mask
    for hit in matcher.match(scene, min_score=0.75):
        print(hit.center, hit.angle, hit.scale, hit.score, hit.quad)
```

每个实例保存一个模板，可对后续图像反复调用 `match`。匹配返回列表，未检出时为空。图像使用 `uint8` 灰度、BGR 或 BGRA 数组。训练遮罩使用与模板原图同尺寸的单通道 `uint8` 数组，零值排除该像素。中心点和四角均使用场景图像的像素坐标，角度以顺时针为正。

搜索范围由 `angle_start` 和 `angle_extent`（角度跨度）指定，默认覆盖 −30° 到 +30°。`scale_min` 和 `scale_max` 默认均为 1。`max_matches=0` 保留全部通过筛选的结果。默认执行后端为 `avx2`，可用 `shape_gradient.avx2_available()` 检查 CPU 支持情况，或显式选择 `scalar`。

系统模板编辑器可以在 `add_template` 中传入 `weak_threshold` 和 `strong_threshold` 设置 Canny 阈值。`feature_levels()` 返回各层实际使用的特征，每个特征包含相对该层模板中心的 x、y 偏移和单位梯度方向 dx、dy。`restore_features(width, height, levels)` 可从已保存或编辑的特征恢复匹配器，宽高以原模板像素为单位。

## 重新编译

在 Visual Studio 2022 的 Developer PowerShell 中进入 `EmbeddingTest` 根目录，安装 CPython 3.12、pybind11、CMake 和 OpenCV 4.13.0 的 x64 开发包。将环境变量 `SHAPE_OPENCV_BUILD` 指向包含 `OpenCVConfig.cmake` 的 OpenCV 构建目录。

```powershell
$gradPython = py -3.12 -c "import sys; print(sys.executable)"
$gradBuild = Join-Path $env:TEMP 'EmbeddingTest-shape-gradient-build'
cmake -S _dev_only/vendor/shape_gradient -B $gradBuild -G 'Visual Studio 17 2022' -A x64 "-DPython_EXECUTABLE=$gradPython" "-DOpenCV_DIR=$env:SHAPE_OPENCV_BUILD"
cmake --build $gradBuild --config Release --parallel
cmake --install $gradBuild --config Release --prefix .
```

`upstream` 的五个算法源文件来自 `ModSystem.BuiltinMods` 提交 `9bc0f762788aa14cc57e00eb4cf134e4c2008db6` 的 `modules/GradientShapeMatchPackage/native/upstream`。`bindings.cpp` 将 NumPy 图像和 Python 参数映射到该算法。编译时仅 AVX2 内核使用 `/arch:AVX2`。
