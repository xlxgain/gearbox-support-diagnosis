# 数据与执行依赖说明

本候选工程的数据目录保存文件级契约和清单，不包含原始信号、大型特征、窗口数组或训练权重。本文原第一阶段说明的路径限制，已由新包装器部分处理，见下方当前状态。

| 数据集 | 固定文件划分（train_pool/val/test） | 特征准备链 | 经典实验输入 |
|---|---|---|---|
| MCC5 | 144/48/48 | V5 00B原始清单→00C metadata→00D划分→00E窗口→00M clean time-WPT | `data/kcte_rra_v5/MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv` |
| Aalto | 250/157/18 | V5 08A契约→08B文件划分/窗口→08C clean time-WPT→08D锁定 | `data/kcte_rra_v5/Aalto/05_feature_sets/main_acc_top3_v5_00M/C63_no_constant_time.csv` |
| Paderborn | 1600/480/479 | V5 09A/B清单标签→09C/09D与09D2 SIGNAL_OK→09E特征→09G轴承互斥划分 | `data/kcte_rra_v5/Paderborn/04_features/paderborn_C63_native_time_wpt_w8192_s8192.csv` |

上表描述静态来源关系，不是本阶段实际运行记录。Aalto历史选择步骤仅保存来源，目前暂停调查和重算，沿用acc3、acc4、acc1契约。

MCC5原始信号张量由V5 06B构建；正式R20 patched 06A的manifest引用`data/kcte_rra_v5/MCC5/07_deep_tensors/V5_06B_deep_raw_window_tensor_bank`。记录形状为9024×3×8192，通道顺序为gearbox_vibration_x/y/z。张量及tensor_bank_index故意不附带，未进行重新生成或数值核验。

## 已保存与故意省略

- 保存所有三套正式文件划分原字节、文件级metadata、传感器和特征列名、锁文件、主要manifest、逐次指标和汇总等轻量结果。
- 轻量输出单文件上限为2 MiB；只检查已白名单步骤的直接文件及明确允许的Aalto/Paderborn/filelevel_eval子目录。
- 不递归复制evidence_files、run_shards、features、feature_sets及历史重复交付包。少量小型文件级预测表可作为配对统计证据保留，窗口预测库不复制。
- 只复制JSON名称/契约，不复制data中大型特征CSV；只保存张量label_map及构建manifest，不复制张量数组或权重。
- 原始文件中的绝对路径和原哈希记录不重写。新目录中的缺失文件需按来源映射解释，不能把旧绝对路径当作运行许可。
- 原始运行的output_hashes可能列出未附带文件，属于历史完整输出登记；当前候选范围以`provenance/source_mapping_sha256.csv`为准。

## 运行能力的界限

公共BSM、CBI、文件级评价、特征契约模块已检查导入，但没有以新实验验证其统计结论。只读汇总查看工具可直接使用已复制结果。经典与深度训练需要外部大输入；数据准备需要原始数据及窗口路径适配；部分后处理需要未附带预测数据。

`configs/paths.example.json`由`tools/run_experiment.py`和`tools/prepare_data.py`实际消费。包装器会校验外部C63哈希，在`runs/`复制小型metadata和源码，只修改运行副本中的路径常量；MCC5真实受限smoke已经通过。原历史脚本不直接读取新配置，也没有修改旧CSV路径列或链接外部目录。

上游feature/tensor生成、外部/深度训练和全新环境仍待验证。当前可直接离线重建9项统计，并运行原03C/05D生成10张核对表和6张原命名图。不能将这些核对宣传为所有Table3–6/Figure3–6已经复现。
