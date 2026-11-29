# 稀疏 FBG 感知与柔性穿刺针未来针尖预测

我们研究在柔性针向均质明胶连续进给的过程中，能否用少量光纤布拉格光栅（FBG）测得的曲率及实际进给历史，预测未来目标深度的横向针尖位置，以及 FBG 数量和测区位置如何影响预测效果。首阶段研究限于近似平面弯曲。

**Sparse FBG sensing for flexible needle tip forecasting.** We study whether sparse strain-derived curvature and insertion depth available at a prediction cutoff can support short-horizon lateral tip forecasts in a gelatin phantom, and how sensor layout changes their value.

## 研究流程

```mermaid
flowchart LR
    A[FBG 曲率与实际进给深度] --> B[封存截止点前的观测]
    B --> C[预测未来目标深度的针尖横向位置]
    D[独立相机的目标深度读数] --> E[评分与持值基线比较]
    C --> E
    E --> F[评估三站与四站测区布局]
```

| 工作 | 职责与进度 |
| --- | --- |
| T5 实验平台 | 对同次的 FBG、深度和相机分别留存记录。联合采集已在软件模拟中验证，真实三路同次采集待验。 |
| PRED 针尖预测 | 封存截止点前的数据，按未来进给距离输出针尖位置及预测记录。已通过合成数据软件闭环，真实预测精度待独立视觉评分。 |
| N1 测区设计 | 在配对仿真中比较三站与四站布局。布局结果随工况和噪声变化，当前仍在评估，设计尺寸待实物计量。 |

## 复算 PRED 1.4.0 的合成预测

已验证环境为 Python 3.12.10、NumPy 2.5.3 和 SciPy 1.18.1。在仓库根目录运行以下命令。最后一个命令的输出目录需要尚未创建。

```sh
cd prediction
python -m pip install -r requirements.lock
python -m needle_prediction predict --input fixtures/dev_07/observations.jsonl --config fixtures/dev_07/config.json --origin-mm 5 --out demo_result
```

`demo_result/receipt.json` 应显示 `PREDICTED` 和 `SYNTHETIC`，以及目标深度 10、15、25 mm 的预测；`origin_posterior.npz` 保存 5 mm 截止点的后验。合成输入和冻结模型取自 PRED 1.4.0 软件验收，运行时会验证冻结依赖的 SHA-256。合成收据只用于复现计算流程，现场精度需要独立试次与测量。

## 运行轻量合成评分示例

需要 Python 3.9 或更新版本，无需第三方依赖。

```sh
python demo.py
```

脚本生成三条确定性的合成试次，在指定进给深度选取当前与历史观测，比较持值和线性外推。预测跨度为 +5、+10、+20 mm。目标深度的模拟参考只在评分时读取。程序保留截止点缺站和目标超程的记录，按跨度输出可评分窗口数及平均绝对误差，单位为 mm。

轻量示例使用人为定义的传感器代理值和位移关系，演示数据切分、基线比较和缺项处理。它与上面的冻结力学模型使用不同的合成试次。
