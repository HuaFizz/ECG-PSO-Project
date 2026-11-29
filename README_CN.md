# 基于粒子群优化的 ECG 滤波参数自动校准

本项目使用粒子群优化（PSO）自动搜索 Butterworth 带通滤波器的截止频率，以校准集平均归一化平方误差（NMSE）为目标，并在独立 ECG 记录上评价冻结参数的性能。提供固定滤波、网格搜索和随机搜索作为对照。

## 数据来源

- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)：ECG 参考记录。
- [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/)：基线漂移（bw）、肌电伪差（ma）及电极运动伪差（em）。

原始数据不随代码分发。参考 ECG 可能包含原生伪差，并非绝对无噪真值。

## 安装与运行

在项目根目录执行（Python 3.11 或 3.12，CPU 即可）：

``` bash
conda create -n ecg_pso python=3.11 -y
conda activate ecg_pso
python -m pip install -r requirements.txt
```

下载所需数据，或导入已有数据库：

``` bash
python download_sample_data.py --profile formal
```

``` bash
python prepare_data.py --mitdb-source "path/to/mitdb" --nstdb-source "path/to/nstdb"
```

运行基础实验及交互界面：

``` bash
python run_project.py check --config configs/demo.json
python run_project.py run --config configs/demo.json
python -m streamlit run app.py
```

运行完整实验：

``` bash
python run_project.py check --config configs/formal.json
python run_project.py calibrate --config configs/formal.json
python run_project.py evaluate --config configs/formal.json
```

修改配置或计算代码后需重新校准。界面中的粒子轨迹为已保存优化状态的回放。

## 方法与实验设计

PSO 粒子编码为低、高截止频率，搜索范围分别为 0.3–1.5 Hz 和 20–100 Hz。采用 Butterworth 带通滤波及 `sosfiltfilt` 离线前后向处理，固定滤波基线为 0.5–40 Hz。

| 设置                     | Demo        | Formal      |
|--------------------------|-------------|-------------|
| 校准 / 测试记录数        | 1 / 1       | 4 / 4       |
| 每组实验条件数           | 27          | 144         |
| 每种搜索的目标函数调用数 | 400         | 900         |
| 输入 SNR                 | 0、6、12 dB | 0、6、12 dB |

校准与测试使用不同 ECG 记录和噪声时间池。每段读取 30 秒，仅评价中央 10 秒。PSO 仅在校准集上搜索一组全局参数，测试时冻结参数，以按记录等权汇总的平均 NMSE 为主要指标，同时报告 SNR、PRD 和 RMSE。

## 项目结构

- `ecg_pso/`：数据处理、滤波、PSO 和评价模块。
- `configs/`：实验配置。
- `run_project.py`：实验运行入口。
- `app.py`：Streamlit 交互界面。
- `notebooks/`：算法演示 Notebook。
- `results/`：实验指标、收敛曲线和波形图。

## 结果与局限

PSO 降低了校准集误差，但在当前独立测试集上的总体表现未超过固定滤波。该项目为离线信号处理研究原型，不具备临床诊断或在线自适应噪声识别能力。

## 参考资料

- PSO 核心循环改写自教学示例 `Tutorial5_SwarmIntelligence.ipynb`（Task 2）。
- Moody and Mark, MIT-BIH Arrhythmia Database, PhysioNet. DOI: 10.13026/C2F305.
- Moody et al., “A noise stress test for arrhythmia detectors,” Computers in Cardiology, 1984.
- [SciPy signal processing documentation](https://docs.scipy.org/doc/scipy/reference/signal.html).
- Azzouz et al., “An efficient ECG signals denoising technique based on the combination of particle swarm optimisation and wavelet transform,” Heliyon, 2024. DOI: 10.1016/j.heliyon.2024.e26171.
