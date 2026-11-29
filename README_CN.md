# 基于粒子群优化的 ECG 滤波参数自动校准

本项目把CityU BME6145 Tutorial 5 的 PSO 函数优化示例改写为可运行的 ECG 参数校准与评价系统。主算法仍然是 PSO：粒子的两个坐标代表带通滤波器的两个截止频率，目标函数是开发记录上的平均归一化平方误差。代码同时提供固定滤波、同预算网格搜索和随机搜索作对照。

项目采用真实 MIT-BIH ECG 与 NSTDB 噪声，生成可复现的受控混合信号。**参考波形是加噪前的原始记录，仍可能含有固有伪差；不称为绝对无噪真值。**本原型是离线前后向滤波，不是临床诊断系统，也不是自动识别噪声类型的在线自适应设备。

包内 `results/demo` 与 `results/formal` 是交付前真实执行的示例结果；运行命令后会写入你本机的新结果。验证范围和实际结论见 `docs/VALIDATION.md`：PSO改善了校准目标，但当前正式测试总体未超过固定参数。

## 1 先把项目跑起来

将本文件所在的 `ECG_PSO_Project` 文件夹解压到一个固定位置，例如 `D:\ECG_PSO_Project`。打开 **Anaconda Prompt**，逐行执行：

```bat
conda create -n ecg_pso python=3.11 -y
conda activate ecg_pso
cd /d D:\ECG_PSO_Project
python -m pip install -r requirements.txt
```

`cd /d` 是 Anaconda Prompt/cmd 的写法。如果使用 PowerShell，改用 `Set-Location D:\ECG_PSO_Project`。项目使用 CPU，默认环境不需要 CUDA。锁定依赖在 Python 3.12 环境中已实际运行；这些版本声明支持 Python 3.11 及以上。本地可优先使用 3.11 或 3.12。

### 导入已经下载的数据

先解压两个数据库 ZIP，再运行；请替换下面两个来源目录：

```bat
python prepare_data.py --mitdb-source "D:/Downloads/mit-bih-arrhythmia-database-1.0.0" --nstdb-source "D:/Downloads/mit-bih-noise-stress-test-database-1.0.0"
```

脚本会递归寻找记录文件，复制本项目所需的 8 条 ECG 和 3 条噪声到 `data/mitdb` 与 `data/nstdb`，保留原下载文件。已经存在且内容一致的文件会复用，内容冲突会报错，不会覆盖。只下载了118/119的用户加 `--profile demo`。

也可以手动将 `.dat`、`.hea`、可选 `.atr` 放入对应目录。文件名前缀必须一致，读取记录时不要给 `wfdb.rdrecord` 传 `.dat` 后缀。

若没有本地数据，可选择重新下载所需记录：

```bat
python download_sample_data.py --profile formal
```

原始数据库不随代码包分发。已有数据时不必再次下载。

### 检查数据

```bat
python run_project.py check --config configs/demo.json
```

成功后检查 `results/demo/data_check.csv` 与 `results/demo/figures/reference_calibration.png`、`reference_test.png`。原始参考图中浅色区域是计分窗口。先检查缺失、采样率、导联和明显截断，再进行性能实验；不要根据降噪结果反复挑选有利窗口。

### 运行最小实验

```bat
python run_project.py run --config configs/demo.json
```

该命令先在118上校准四种滤波方案，再固定参数，在119上评价。不会在测试片段上重新寻优。`PSO iteration`是校准进度，之后会继续运行同预算网格/随机搜索；因此最后一条PSO进度不代表整个命令已经完成。

### 启动交互 Demo

```bat
python -m streamlit run app.py
```

浏览器打开终端显示的本地地址。先选择Demo配置并加载或运行校准，再选择测试记录、噪声与强度查看波形和指标。粒子滑块展示**已完成优化的历史回放**，不是重新运算。实际校准过程中会更新进度。

### 运行正式课程实验

```bat
python run_project.py check --config configs/formal.json
python run_project.py run --config configs/formal.json
```

更细的分步执行：

```bat
python run_project.py calibrate --config configs/formal.json
python run_project.py evaluate --config configs/formal.json
```

修改JSON配置或科学计算代码后必须重新校准。系统会核对配置、代码及校准数据的摘要，拒绝用旧参数伪装成新实验。Notebook中也不要原地修改已加载的配置对象；应修改配置文件后重新加载。

## 2 实验协议

|设置|Demo|Formal|
|---|---|---|
|校准记录|118|100、103、115、118|
|测试记录|119|112、113、117、119|
|每条上下文起点 秒|120、240、360|120、240、360、480|
|上下文/计分窗口|30秒/中间10秒|30秒/中间10秒|
|噪声|bw、ma、em|bw、ma、em|
|目标输入SNR|0、6、12 dB|0、6、12 dB|
|每组混合case数|27|144|
|粒子数/更新轮数|20/19|30/29|
|每种搜索适应度调用|400|900|
|网格|20×20|30×30|

Formal的144个测试case来自4条独立受试者记录，不是144名患者；5种处理方法会生成720行 `test_metrics.csv`。重复窗口、噪声与SNR条件相关，汇总优先以记录为单位。

ECG按通道名称选`MLII`，采样率来自头文件。NSTDB噪声以数字样本读取并按目标SNR配幅；其零增益字段不被解释成可靠mV标定。噪声校准池为0–600秒，测试池为900–1500秒，完整30秒噪声窗不得越界。同一ECG与噪声配对在不同SNR条件下复用，同一case在所有方法之间完全一致。

所有校准记录和噪声条件共同确定**一个全局参数向量**。UI中选择噪声类型只是切换受控实验条件，不代表系统已经自动识别真实噪声。

## 3 指标和目标函数

中心计分区记作C。在整个30秒上下文中分别减去ECG和噪声在C中的均值，得到x与n；不对滤波后的结果做额外幅度匹配或延迟优化。

```text
alpha = sqrt(sum(x[C]**2) / sum(n[C]**2)) * 10**(-SNR_target / 20)
y = x + alpha * n
NMSE = sum((estimate[C] - x[C])**2) / sum(x[C]**2)
SNR_out = -10 * log10(NMSE)
PRD = 100 * sqrt(NMSE)
RMSE = sqrt(mean((estimate[C] - x[C])**2))
```

PSO最小化所有校准case的平均NMSE。SNR、PRD、NMSE是同一能量误差的不同表达，不能当成三条独立有效性证据。用`snr_gain_db = output_snr_db - input_snr_db`衡量相对于含噪输入的变化；用`PSO输出SNR - fixed输出SNR`衡量相对于固定滤波的变化，两者不要混淆。

测试阶段以逐记录等权汇总的 **mean NMSE** 为主要指标。上面SNR与NMSE的等式针对单个case；表中的mean SNR是逐case取对数后再求均值，**不等于 `-10 * log10(mean NMSE)`**。平均NMSE与平均SNR因非线性变换可能产生不同的排名，报告时保持主指标不变。

本项目统一在完整上下文滤波，只给中心10秒计分。两侧各10秒上下文用于降低边界影响；这是工程处理，不保证任何参数或波形下端点影响都消失。

## 4 从 Tutorial 5 改写了什么

核心来源：用户提供的`Tutorial5_SwarmIntelligence.ipynb`，Task 2，代码cell16（从0开始编号）。

|原Tutorial|本项目改写|实现位置|
|---|---|---|
|Rastrigin的x、y|低截止和高截止频率，单位Hz|`ecg_pso/pso.py`|
|统一边界[-5.12,5.12]|逐维边界[0.3,1.5]与[20,100]Hz|`configs/*.json`|
|解析函数值|校准ECG恢复误差mean NMSE|`ecg_pso/core.py`中的`make_objective`|
|随机初始化、零速度、pbest/gbest|保留原计算顺序与逐粒子即时gbest更新|`run_pso`|
|`.copy()`|保留，防止历史坐标被后续更新覆盖|`run_pso`|
|current_history/best_history|保留，增加粒子轨迹和适应度调用数|`run_pso`|
|数学函数可视化|ECG波形、逐记录结果、失败案例、粒子回放|`plots.py`、`app.py`|
|改变惯性w|保留为校准集参数敏感性实验|`run_project.py sensitivity`|

`docs/TUTORIAL_MAPPING.md`提供更细的逐项说明；`notebooks/Tutorial5_ECG_PSO.ipynb`沿教学顺序展示读取、加噪、目标函数、PSO源码、校准和测试。`reference/tutorial5_run_pso_original.py`保存用户教程中的原函数片段，`docs/tutorial5_pso_diff.patch`用于阅读差异。

滤波器调用定义为`butter(N=2, [low, high], btype='bandpass', fs=fs, output='sos')`与`sosfiltfilt`。N=2为原型阶数，单遍带通为4阶；前后向处理的幅度响应还会平方。两个搜索范围及固定0.5–40Hz均是预设工程选项，不是临床诊断带宽标准。

## 5 建议的实施顺序与完成条件

1. 数据检查：所有要求记录可读、fs一致、MLII存在、无无穷或缺失；保存原参考图。
2. 加噪验证：实测输入SNR与0/6/12dB匹配，窗口与噪声起点写入manifest。
3. 基线验证：固定滤波与未处理输入共用同一个case和计分区间。
4. PSO校准：best_history不递增，参数在范围内，调用数符合P(T+1)。
5. 搜索对照：网格/随机与PSO相同预算，比较校准误差、耗时和冻结后测试误差。
6. 正式评价：全部预设测试case均保留；有负提升就记录，不切换测试记录或种子追求好结果。
7. 展示与报告：用真实CSV作表，保留典型和失败波形，最后准备10页PPT与约1分钟英文Demo视频。

## 6 自动生成的输出

|文件|用途|
|---|---|
|`data_check.csv`|信号基础信息与读取检查|
|`calibration_manifest.csv` / `test_manifest.csv`|每个case的ECG、噪声起点、SNR与配幅比例|
|`calibration.json`|冻结参数、PSO轨迹、环境、配置/代码/数据摘要|
|`calibration_comparison.csv`|各方法校准NMSE、截止频率、调用数、搜索时间|
|`test_metrics.csv`|逐case逐方法的完整测试指标|
|`record_summary.csv`|每记录每噪声每强度的均值|
|`record_overall.csv` / `overall_summary.csv`|每记录总体及等权记录均值/范围|
|`summary.csv`|按噪声和强度分组的记录均值|
|`paired_differences.csv`|同case的PSO与固定参数差异|
|`evaluation_info.json`|实际测试数量、SNR校验误差、正负改善案例数|
|`figures/convergence.png`|相同调用预算下的校准收敛|
|`figures/particles.png`|初始/最终粒子位置|
|`figures/snr_gain_by_noise.png`|不同噪声下的测试SNR改善|
|`figures/record_performance.png`|逐测试记录结果|
|`figures/waveform_typical.png` / `waveform_failure.png`|按预设描述规则挑选的中位差异/最差差异案例|

两个展示案例的选择仅用于描述，全部测试case仍保留；它们不用于反向调参。PNG旁边保存对应采样值CSV，便于核查。

## 7 可选扩展实验

```bat
python run_project.py robustness --config configs/demo.json
python run_project.py sensitivity --config configs/demo.json
```

第一条改变PSO种子0–4，第二条改变惯性w为0.2/0.5/0.9。两者只分析校准集，不替换主实验seed42的参数，也不按测试集表现挑选赢家。需要更大实验时将demo配置改成formal配置。

后续可研究小波阈值或更丰富的滤波器参数，但应作为另一个预先定义的扩展实验，不能把新方法的结果混入当前固定协议。二维优化中网格搜索可能与PSO相当或更好，这本身是有价值的结果。

## 8 检查代码与打开Notebook

```bat
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Notebook可在VS Code或Jupyter中打开。若希望使用JupyterLab：

```bat
python -m pip install jupyterlab
python -m jupyter lab
```

选择当前`ecg_pso`环境的Python kernel，然后从第一格顺序运行。不要只复制Notebook而丢弃`ecg_pso`文件夹，它们共同构成项目。Notebook缺少真实数据时会明确报错，不会静默替换为合成ECG。

## 9 故障排查

|现象|处理|
|---|---|
|找不到118.hea等|确认已解压且通过prepare_data导入；检查data_root|
|多个同名hea|将来源目录指向具体数据库，避免混入old/x_mitdb或重复解压目录|
|ModuleNotFoundError|激活ecg_pso后使用`python -m pip install -r requirements.txt`|
|配置/代码变化提示|重新运行calibrate，再evaluate；不要手工修改artifact摘要|
|SNR异常或全零|检查采样值/窗口/噪声能量；脚本会拒绝退化信号|
|PSO不如固定参数|检查校准与测试差异，并如实报告；不要删除失败case|
|网页仍显示旧结果|使用正确配置，重新加载已校准结果；配置变更后重跑校准|
|中文路径问题|优先使用英文项目根目录；JSON路径使用`D:/...`或转义反斜线|

## 10 来源与引用

1. 课程《Project PPT Report》PDF第1页；LN01 PDF第5页（印刷p.4）：10页PPT、约1分钟Demo视频。
2. 课程`Tutorial5_SwarmIntelligence.ipynb`，Task2，代码cell14、16、18、20。PSO主循环据此改写。
3. G. Moody and R. Mark, MIT-BIH Arrhythmia Database, version 1.0.0, PhysioNet, 2005. https://physionet.org/content/mitdb/1.0.0/ ，doi:10.13026/C2F305。
4. G. B. Moody, W. E. Muldrow, and R. G. Mark, “A noise stress test for arrhythmia detectors,” Computers in Cardiology, vol.11, pp.381–384, 1984. 数据：https://physionet.org/content/nstdb/1.0.0/ 。
5. SciPy official documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html ；https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html 。
6. A. Azzouz et al., “An efficient ECG signals denoising technique based on the combination of particle swarm optimisation and wavelet transform,” Heliyon, vol.10, no.5, Art.no.e26171, 2024, doi:10.1016/j.heliyon.2024.e26171。https://pmc.ncbi.nlm.nih.gov/articles/PMC10918013/ 。该论文优化小波设置，本项目优化两个截止频率；不把文献数值当作本项目结果。

详细实施方案、PPT内容分配和英文演示脚本见随附中文Word手册。先运行Demo了解流程，再运行Formal生成自己的结果。
