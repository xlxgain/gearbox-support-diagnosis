# 中文使用说明

候选仓库保留历史V5/V7实现和结果来源，新增外部路径、隔离运行及独立统计核查。没有完成全部20次训练复现；Aalto、04E、06J争议仍开放。

## 安装及无需大数据的检查

在仓库根目录创建自己的环境，不要复用原始研究工作区作为输出位置：

```text
python -m venv .venv
# 激活：Windows用 .venv\Scripts\Activate.ps1；Linux/macOS用 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -B -m unittest discover -s tests -v
python -B tools/check_candidate.py
python -B tools/rebuild_results.py --tag my-offline-check
python -B tools/rebuild_legacy_assets.py --module cbi --tag my-cbi-assets
python -B tools/rebuild_legacy_assets.py --module external --tag my-external-assets
```

`rebuild_results.py`只从已有文件级预测/逐次指标生成CSV、数值核对JSON及3张检查用PDF，写入新`runs/my-offline-check`。已有目录拒绝覆盖。无需原始数据、特征或PyTorch。新PDF不是已验证的论文最终版式。
其中`rebuild_results.py`生成独立核算和PDF；两个`rebuild_legacy_assets.py`入口运行原03C/05D统计绘图代码，已核对10张CSV并生成6张原命名PNG，但不据此推断最终稿编号。

本阶段在现有Python 3.13.14/Windows环境通过22项测试、安装检查和离线重建，未启动训练，见[本阶段验证记录](../reports/engineering_validation_20261022.json)。更早的全新环境安装记录单独保存在`reports/readme_validation.json`；Linux及Python 3.11的GitHub Actions已配置但尚未实际运行。`constraints-observed.txt`不是历史精确锁文件。

## 数据配置与smoke

复制`configs/paths.example.json`为忽略的`configs/paths.local.json`，填写外部输入路径。C63必须与正式哈希一致，见[数据说明](DATASETS.md)。

```text
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --tag my-mcc5-smoke --smoke-selectors cbi_lucf_v1 label_uniform_random --execute
python -B tools/run_experiment.py external --dataset Paderborn --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py deep --paths configs/paths.local.json --verify-inputs
python -B tools/prepare_data.py --dataset MCC5 --paths configs/paths.local.json
```

没有`--execute`只校验/计划，默认smoke。外部和深度入口没有真实数据运行验证；深度需额外安装`requirements-deep.txt`并提供外部张量bank。数据准备入口目前仅支持原始清单，不宣传未经验证的一键原始信号→正式C63/张量命令。

`--mode full`显式选择20次历史设置，可能耗时很长，本轮未执行。唯一真实数据smoke是MCC5一个预算、一次重复、LightGBM与两个声明的选择器，不替换历史结果。

包装器在`runs/<tag>`复制源码及小型metadata，只适配文件路径字符串并记录；不改CBI目标、固定划分、种子和指标。运行根不指向原工程，不建立可写外部链接。

## 结果与公开边界

`show_baseline.py`查看旧汇总；`rebuild_results.py`独立重算。MCC5/R20从文件级预测核对；Aalto/Paderborn仅核对逐次指标的均值/标准差，不能等同于选择争议已解决。

Table3–6/Figure3–6见[复现状态](REPRODUCTION_STATUS.md)。缺少最终稿编号映射时不把相关数值通过写为编号图表通过；59.0%联合判据和Figure6 FULL近邻来源仍未验证。

许可证、作者与引用、仓库地址/DOI、最终稿编号、数据清单和衍生结果公开范围需作者确认。没有创建远程或上传。公开副本中的机器私有根路径已遮蔽，原始SHA256与转换记录仍保留。
