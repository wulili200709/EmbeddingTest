# LC System 打包发布

项目使用 PyInstaller 单目录模式。运行电脑不需要安装 Python 或执行 `pip install`，但必须复制完整发布文件夹，不能只复制 EXE。

## 完整版

更新项目根目录的 `VERSION` 后，双击 `build_release.bat`。默认优先复用上次的编译结果，生成独立的发布文件夹，不创建 ZIP。

也可以在项目目录指定本次打包版本。命令行的版本参数只用于本次构建，不改写源码中的 `VERSION`。

```bat
build_release.bat 3.1.0
```

如需直接运行 PowerShell 脚本，可使用

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build_py312.ps1 -Version 3.1.0
```

默认输出目录为

```text
artifacts\packages\full\LC System V3.1.0\
```

| 需要 | 命令 |
| --- | --- |
| 按项目版本快速打包 | `build_release.bat` |
| 同时生成 ZIP | `build_release.bat -Archive` |
| 强制重新分析依赖并完整编译 | `build_release.bat -FullRebuild` |
| 指定版本、强制完整编译并压缩 | `build_release.bat 3.1.0 -FullRebuild -Archive` |

### 复用规则

- 保留 `artifacts\build\full\LC_System\` 内的构建缓存和上次发布文件夹。首次构建或缓存缺失、损坏时，脚本自动完整构建。日志中的 `Reusing dependency analysis` 表示本次复用了依赖分析，`Compiling` 后面是需重新编译的模块数。
- 脚本按内容检查项目代码，复用未变的编译模块。Python 或 PyInstaller 版本变化、引入新的外部导入、删除模块、打包规则或依赖变化时会重新分析。修改动态加载逻辑、插件或以相同大小和时间戳替换依赖后，建议使用 `-FullRebuild`。
- 按上次构建清单核对运行文件的大小和修改时间，优先从旧版并行复制。旧版文件缺失或已修改时从原始依赖补齐。新旧目录各自独立，生成后可单独复制到运行电脑。
- 完整构建和增量构建都只带一个空白产品 `Default`。包内 `EmbeddingTest\.qr_session\products.json` 只登记并选中 `Default`。产品文件取自 `tools/templates/default_session`，不会复制本机或旧包的产品、样本、产品模型库、备份或已删除的产品。
- 每次从当前项目收集软件配置、通用推理模型和版本说明，生成干净的账户库、EXE 版本信息、构建清单和发布记录。不会继承旧发布目录的运行日志、账户变更或额外文件。

## 轻量版

```bat
build_lite_release.bat 3.1.0
```

输出：

```text
artifacts\packages\lite\LC System Lite V3.1.0\
artifacts\packages\lite\LC_System_Lite_V3.1.0.zip
```

Full 和 Lite 默认分别输出到 `artifacts\packages\full` 和 `artifacts\packages\lite`。
发布包入口固定为 `LC System Lite.exe`，包内还会生成 `README_LITE.txt` 作为版本标识。

Lite 使用 HALCON 小图或普通外部图片进行离线训练、测试时，目标电脑不需要
安装 Python、项目依赖或相机驱动；必须解压并复制完整发布目录，不能只复制 EXE。
如果需要连接实体相机、采集卡或 IO 硬件，仍然需要安装对应厂商的系统级驱动。

轻量版默认同时生成 ZIP，使用 `build_lite_py312.ps1 -SkipArchive` 可跳过压缩。完整版也兼容原来的 `-SkipArchive` 参数。

## 通用选项

如果省略 `-Version`，构建脚本读取项目根目录的 `VERSION`。

脚本会自动查找本机 Python 3.12。如果 Python 安装在自定义位置，可指定：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build_py312.ps1 -Version 3.1.0 -PythonExe "D:\Python312\python.exe"
```

Lite 指定自定义 Python 路径时使用：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build_lite_py312.ps1 -Version 3.1.0 -PythonExe "D:\Python312\python.exe"
```

需要把产物输出到其他目录时，可增加 `-OutputPath "D:\LC-Releases"`。该参数直接指定发布文件夹和 ZIP 的父目录，不会再追加 `full` 或 `lite`；相对路径以项目根目录为基准，与启动命令所在目录无关。

构建中间文件集中存放于：

| 用途 | Full | Lite |
| --- | --- | --- |
| PyInstaller 工作文件 | `artifacts\build\full` | `artifacts\build\lite` |
| 临时版本信息和构建清单 | `artifacts\build\metadata\full` | `artifacts\build\metadata\lite` |

Full 打包使用的干净账户数据库也生成在 `artifacts\build\metadata\full\audit.db`，再复制到包内 `EmbeddingTest\records`。项目运行数据 `.qr_session`、`config`、`records` 的位置不变。

旧的 `dist*` 发布目录保留原位，新构建不会自动移动或覆盖它们。根目录原来的 `dist-build`、`dist-build-lite` 和 `.build-metadata` 不再被上述构建入口使用；清理旧中间文件前应确认没有其他旧脚本正在使用。同版本重复发布会另加时间后缀，既有发布历史和自动版本记录继续保留在 `releases`。

版本号会同时写入：

- 软件界面版本；
- Windows EXE 文件版本和产品版本；
- 发布文件夹及可选的 ZIP 文件名；
- 包内 `EmbeddingTest\VERSION`；
- 包内 `EmbeddingTest\build_manifest.json`。

打包电脑需要 Python 3.12、PyInstaller 及 `requirements.txt` 中的依赖。运行电脑无需这些 Python 环境；相机或 IO 硬件所需的系统级驱动仍需按硬件要求安装。
