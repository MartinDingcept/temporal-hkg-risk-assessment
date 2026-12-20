# T-HyperRisk · 时序超关系知识图谱人员风险评估系统

本项目将人员、网点与链路三个评估模块统称为 **T-HyperRisk**。系统使用 PyTorch 将寄递运单建模为带时间和业务属性的关系，展示如何从同一批运单中分别评估**人员、网点和有向运输链路**，并从模型输出回查关联运单。

## T-HyperRisk 公开示例

本仓库按实体划分数据，评估低、中、高三级分类。

**2,500 条合成运单 · 528 名合成人员 · 96 个网点 · 1,356 条有向链路**　[数据摘要](data/synthetic/summary.json) · [模型结构](models/README.md) · [快速运行](#快速运行)

[数据与隐私](#数据与隐私) · [图谱建模](#一张运单如何进入图谱) · [实验评估](#实验评估)

## 数据与隐私

原始业务数据涉及个人信息和寄递记录，受保密要求限制，不随代码公开。仓库仅提供[合成数据生成脚本](data_preparation/generate_synthetic.py)、[示例配置](configs/teaching_profile.json)和虚构运单，供读者运行建图、训练和评估流程。

请将私有数据保存在仓库外。训练生成的排名、关联运单、划分表和日志可能包含逐条记录，分享结果时只使用经过审查的汇总指标。

## 一张运单如何进入图谱

以 [运单表](data/synthetic/waybills.csv) 第一条记录 `SYN-W00001` 为例。人员图记录谁寄给谁，网点图记录从哪里寄到哪里。两个视角共用运单 ID，因此可以保留同一对端点之间每次寄递的差异。

```mermaid
flowchart LR
    P["寄件人 SYN-P0373"] --> W["运单 SYN-W00001"]
    W --> Q["收件人 SYN-P0527"]
    A["出发网点 SYN-O017"] --> W
    W --> B["目的网点 SYN-O063"]
    W -.-> T["3 月 1 日寄出 · 3 月 4 日签收"]
    W -.-> I["练习本套装 · 0.63 kg · 跨市"]
```

寄出时间、签收时间、物品类型等字段作为这次关系的限定信息保留下来。人员和网点模型按收发角色传递消息，再用注意力机制汇总关联运单。链路模型则把同方向、同起讫网点的多张运单聚合成一条链路。

| 任务 | 模型输入与输出 | 实现 |
| --- | --- | --- |
| 人员 | 汇总寄出和收到的运单，分别预测涉毒、涉爆、涉恐三个维度的低、中、高等级 | [人员模型](models/person_risk_model.py) |
| 网点 | 汇总出发和到达的运单，预测同样三个维度的等级 | [网点模型](models/outlet_risk_model.py) |
| 链路 | 按有向网点对聚合运单，预测综合等级。监督标签取链路内最高风险等级 | [链路模型](models/link_risk_model.py) |

时间信息以寄出和签收字段参与运单表示。当前实现使用已知运单风险信息，适合回顾性分析。按实体划分的实验无法验证未来风险预测能力，模型输出不能用于对真实人员作出判断。

## 快速运行

下载仓库并进入包含 `requirements.txt` 的根目录。以下命令使用 Python 3.12 和 Windows PowerShell，训练默认使用 CPU。仓库已包含[合成数据](data/synthetic)，无需另行下载。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m training.run_experiments --epochs 1 --d-model 24
```

上面的命令用 1 轮训练检查整个流程。要运行默认的 24 轮实验，执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m training.run_experiments
```

[实验入口](training/run_experiments.py) 依次构建数据集、导出链路表、训练三类模型，随后在 800 条示例运单上运行直接监督和弱监督演示，最后评估测试集。中间文件写入 `work/`，训练输出写入 `results/`。重新运行前请备份需要保留的结果。

## 实验评估

[划分脚本](training/partitions.py) 按实体的最高风险等级分层抽样。人员和网点按风险维度分别评估，链路评估综合等级。每项任务都以训练集中最常见的等级作为基线。

| 评估内容 | 如何解读 |
| --- | --- |
| 准确率 | 测试集中预测正确的样本占比，需与多数类基线同时查看 |
| Macro-F1 | 对低、中、高三个等级的 F1 等权平均，无法计算的单类 F1 记为 0 |
| 混淆矩阵 | 行为真实等级，列为预测等级，可查看中、高等级被判为低等级的数量 |

训练完成后，打开 `results/person/`、`results/outlet/` 或 `results/link/` 下的 `test_metrics.json` 查看本次运行的测试指标。排名表包含训练、验证和测试对象，不能直接用来计算测试集表现。

要在已有划分和分数表上[重新计算指标](tests/evaluate.py)，可在仓库根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m tests.evaluate
```
