# 数据卡与超参表（SMS-CT / GSC-Motif，TPAMI 投稿版）

配套脚本：`scripts/build_bbbp.py`、`scripts/run_good_gate.py`、`scripts/run_gsc.py`。
所有数字由脚本生成，本文件只做记录，不手改结果。

---

## 1. 数据集总览

| 数据集 | 角色 | 规模 | 任务 | 偏移轴 | 标签 |
|---|---|---|---|---|---|
| **GSC-Motif**（自建合成） | 主实验 / 机制偏移可控 | 每环境 300 训练 + 300 测试图，20 节点 | 5 属性多标签（K=8 读出） | E1–E4 零环境（协变量/度）、E5 混杂反转、E6 机制翻转 | 已知真值掩码（oracle 可用） |
| **GOOD-HIV**（官方 scaffold） | 真实分子 | train 24 676 / val 8 225 / test 8 226；covariate_test 4 108；concept_test 10 037、concept_id_test 3 258 | 二分类（HIV 活性），3.5% 正类 | covariate（骨架大小）、concept（骨架同时决定标签） | 图级标签；**无 node_gt** |
| **GOOD-ZINC**（官方 scaffold） | 真实分子 + 回归 | 训练上限 12 000 图 | 回归（约束溶解度） | covariate | 连续标签，训练集均值/方差做 z-score |
| **BBBP**（自建 Murcko 划分） | 真实分子 + 平衡标签 | 2 039 分子 → train 1 626 / 未见骨架 413 | 二分类（血脑屏障穿透），正例率 .765 | 未见骨架（scaffold） | 图级标签；**无 node_gt** |
| **BACE**（自建 Murcko 划分，v12 新增） | 真实分子 + 不同靶点族 | 1 513 分子 → train 1 089 / 同骨架 ID 122 / 未见骨架 302 | 二分类（β-分泌酶抑制），正例率 .444（train）/ .507（OOD） | 未见骨架（scaffold） | 图级标签；**无 node_gt** |
| **CHEMBL-IC50**（ChEMBL 29 抽取，v12 新增） | 真实分子 + 大 n | 5 379 分子 → train 3 861 / 同骨架 ID 429 / 未见骨架 **1 089** | 二分类（钠通道 Nav1.7 α 亚基 CHEMBL4296，IC50 ≤ 1 μM），正例率 .614（train）/ .582（OOD） | 未见骨架（scaffold） | 图级标签；**无 node_gt** |
| **CHEMBL-MULTI**（同源，top-8 单蛋白靶点合并） | 真实分子 + **最大 n** | 33 320 分子 → train 23 987 / ID 2 666 / 未见骨架 **6 667** | 二分类（任一 top-8 靶点 IC50 ≤ 1 μM，逐分子取中位数），正例率 .631 / .630 | 未见骨架（scaffold） | 图级标签；**无 node_gt** |
| **DRUGOOD-IC50**（官方 `lbap_core_ic50_scaffold`，v12 新增） | 真实分子 + **官方协议** | 141 814 行 / 98 719 唯一分子 → train **22 304** / iid_val 5 095 / iid_test 31 837 / ood_val 19 774 / **ood_test 19 709** | 二分类（pIC50 ≥ 5，官方阈值），正例率 .943（train）/ .778（ood_test） | 官方 scaffold 域划分（train 7 152 域、ood_test 4 453 域） | 图级标签；**无 node_gt** |

**为什么 BBBP 要自建划分.** MoleculeNet BBBP 的负例集中在少数大骨架系列；按骨架
组大小直接 80/20 划分会让测试集 100% 为正例。`build_bbbp.py` 按**类别配额贪心**
分配骨架组，使两侧正例率为 .764 / .768。这一点在正文中必须写明，否则"自建划分"
会被读成挑数据。

**为什么需要 BBBP.** HIV 的正例率 3.5%，门控在 n=128 时只有 ~4 个正例，统计量
欠功率（§7.12）；BBBP 的正例率 76.5%，用于隔离"标签是否平衡"这一因素。两者
构成对照，不是重复实验。

---

## 2. 来源与许可

| 数据 | 来源 | 备注 |
|---|---|---|
| GOOD-HIV / GOOD-ZINC | GOOD 基准（NeurIPS 2022 D&B），HF 镜像 `citrinegui/GOOD` | 官方 `scaffold` split，zip CRC 校验通过；HIV 989 MB、ZINC 5.4 GB |
| BBBP | MoleculeNet（`scikit-fingerprints/MoleculeNet_BBBP`，HF 镜像） | 2 039 条 SMILES + 二值标签 |
| BACE | MoleculeNet `bace.csv`（deepchem S3，3.9 MB） | 1 513 条 SMILES + `Class`；`build_molnet.py` 用与 BBBP 相同的骨架协议划分（两侧正例率 .444/.507，偏差 .06——比 BBBP 的 .004 大，故 BACE 的所有结论都按"次要证据"处理） |
| CHEMBL-IC50 / CHEMBL-MULTI | ChEMBL 29 sqlite 全库（EBI FTP，`chembl_29_sqlite.tar.gz`，**4 218 778 217 B**），`scripts/curate_chembl.py` 抽取 | 全库 21.7 GB；1 701 799 → **887 655** 条 IC50 记录；**已限定 `target_dictionary.target_type = 'SINGLE PROTEIN'`**（不过滤时最大的几个"靶点"是 `Unchecked`/`NON-PROTEIN TARGET`/细胞系 MCF7、A549、HeLa，不是单端点）。517 → **413** 个靶点通过 min_pos/min_neg=60 |
| DRUGOOD-IC50 | **DrugOOD 官方管线**（`external/DrugOOD`，config `lbap_core_ic50_scaffold`，seed 12345），`scripts/curate_drugood.py` 在**同一份** chembl_29 上跑；`scripts/build_drugood.py` 转图 | 三个必须记录的等价性说明：① 官方 curator 的 `sample` 过滤器即便配置为空也会执行 `smile_legal`（`Filter.__init__` 无条件绑定），因此需要一个能回答"图是否非空"的 dgl 替身（`scripts/mmcv_shim/dgl.py`），否则所有分子被判非法；② 官方查询会先把 ACTIVITIES 全表（约 1 600 万行）读进内存，本文把 `standard_type='IC50'` 下推到 SQL，与 `noises/core.py` 的 `measurement_type=['IC50']` 等价（`--no-prefilter` 可复现原查询）；③ 官方保存的是分离的 JSON（`split` + `statistics`），本文保留原文件 `results/drugood/lbap_core_ic50_scaffold.json` 作为协议产物 |
| GSC-Motif | 本项目 `scripts/run_gsc.py` 生成，固定 seed 可完全复现 | 无第三方许可问题 |

---

## 3. 预处理

- **原子特征（9 维）**：原子序数 one-hot 分箱、度、形式电荷、杂化、芳香性、
  是否在环、氢数。GOOD 官方 `.pt` 已是该格式，不再二次处理。
- **边**：无向，双向索引；不构造边特征（GIN 只用邻居聚合）。
- **标签**：分类用原始 0/1；回归在**训练侧**做 z-score，评估侧用同一 `mu/sd`
  （此前只在评估侧归一化导致 ZINC 数字不可比的 bug 已修，见 §7.12）。
- **类别不平衡**：HIV 用 `pos_weight = n_neg/n_pos`，**refit 与 LR 统计量统一**
  加权（不统一会让 AUC 掉到随机，见 §7.12 的失败记录）。

---

## 4. 超参表

### 4.1 合成基准 GSC-Motif（`run_gsc.Cfg`）

| 项 | 值 |
|---|---|
| encoder | GIN，3 层，hidden 64，dropout .15 |
| epochs / batch / lr / wd | 60 / 8 / 1e-3 / 5e-4 |
| 掩码温度 / L1 | .5 / .02 |
| 读出维度 m | 64 |
| 属性数 K | 8（oracle 掩码按属性广播） |
| 决策层 | `SegmentedGate(q=.10, n_switch=2m=128, n_sim=199)` |

### 4.2 真实分子（`run_good_gate.py`）

| 项 | HIV | ZINC | BBBP |
|---|---|---|---|
| encoder | GIN 3×64，dropout .15 | 同 | 同 |
| epochs | 40 | 30 | 40（**主表**）/ **80（同预算对照，§11.9.1）** |
| batch / lr / wd | 128 / 1e-3 / 1e-5 | 同 | 同 |
| 训练上限 | 9 000 | 12 000 | 4 000 |
| 表征分层 K | 4（k-means on 6 维图统计量，或 Murcko 骨架簇） | 同 | 同 |
| 读出维度 | 64 | 64 | 64 |

**训练预算敏感性（v12-33，必须写进正文）**：BBBP 上 30 → 80 epochs 使我们的
off OOD 从 .713 升到 **.790**，并与 CIGA .793 / GSAT .787 变为统计并列；因此
"落后基线"部分是预算不足的伪影，不是模型缺陷。两套预算都保留（旧表是"预算
不足时门控失效"的忠实记录）。HIV/DrugOOD 已做同等预算扫描（v12-34）：80 epochs 下 HIV concept 差距
3.4→1.8 点（p=.56 并列）、covariate 领先 4.4→0.1 点（p=1.0 并列）、
DrugOOD 排序不翻转（我们 .655 vs CIGA .652，p=.51）。**结论：三个真实基准
在预算归一后没有任何一臂显著高于我们；基线对预算更敏感。**
| 门控 q / n_switch | .10 / 128 | 同 | 同 |
| 种子 | 0–9（10 seeds） | 0–2 | 0–9（10 seeds） |

**基线（v12 口径）**：DIR/GSAT/CIGA/EERM 均在同一骨干上忠实复现
（`run_good_gate.py --method dir|gsat|ciga|eerm`，基线按自身前向评分——v11 曾用
未掩码池化评分，系统性低估，见 §7.17）。BBBP 5 seeds（seeds 0–4）；HIV 3 seeds
（seeds 0–2，n=128，两种偏移，`results/goodbl_{dir,gsat,ciga,eerm}_HIV_*.json`）。

### 4.3 DrugOOD 官方 split（`--dataset DRUGOOD`，v12 新增）

| 项 | 值 |
|---|---|
| 协议来源 | `external/DrugOOD` 官方 curator（`lbap_core_ic50_scaffold`，seed 12345），`scripts/curate_drugood.py` |
| encoder / 读出 / 门控 | 同 4.2（GIN 3×64、64 维读出、K=4、q=.10、n_switch=128） |
| epochs / batch / lr / wd | 30 / 128 / 1e-3 / 1e-5 |
| 训练集 | **官方 train 全部 22 304**（`train_cap=0`，不下采样） |
| 表征分层 | Murcko 骨架簇（`--strata scaffold`，与官方域定义同轴） |
| 支持集 / 评估 | 支持集从官方 `ood_test` 抽取（n=32/128/512），OOD 评估取其后 2 500，ID 取 `iid_test` 的 2 500 |
| 种子 | 0–2（3 seeds；配对符号检验最小 p=.25，只报描述统计） |
| DIR 环境口径 | `--env-mode strata`（K=4 粗分层）：官方 `domain_id` 平均 3 分子/域，批内几乎全为单例环境，invariance 项会静默失效 |

---

## 5. 复现命令（逐表）

```bash
# 主表：三个真实集的 off/seg/full + CI（10 seeds）
python scripts/run_good_gate.py --dataset BBBP --seeds 0,1,2,3,4,5,6,7,8,9 \
       --supports 32,128,256 --shift scaffold --out results/good_gate_BBBP_scaffold_10s.json
python scripts/run_good_gate.py --dataset HIV --seeds 0,1,2,3,4,5,6,7,8,9 \
       --supports 32,128,512 --shift covariate --out results/good_gate_HIV_covariate_10s.json

# 统计层：所有表的一次性重算（CI + 配对符号翻转检验）
python scripts/make_stats.py          # -> results/tables/main.md

# 理论：命题 4 的数值验证
python scripts/verify_theory.py       # -> results/theory_verify.json

# 门控的族错误率 / 功效（含规则 2′ 自助校准）
python scripts/run_fwer.py --seeds 0,1,2,3 --supports 8,32,64,128 \
       --out results/fwer_v12.json
```

---

## 6. 已知局限（写作时必须写进 Limitations）

1. **无 node_gt**：HIV / ZINC / BBBP 都没有原子级真值，所有"掩码质量"读数只在
   合成基准上可得；真实数据上只能做**腐化曲线**（可控地降低掩码质量），不能做
   oracle 对照。这是 §7.15 的边界，不要含糊。
2. **CPU-only**：GTX 750 Ti（2 GB）不可用于 PyTorch CUDA 构建，全部实验在 8 线程
   CPU / 24 GB 上完成；因此训练上限（9k/12k）低于官方 leaderboard 协议，数字
   不可与排行榜直接比较，只做臂间对照（§8 已标注）。
3. **GOOD-ZINC 只跑 3 seeds**：回归档的种子间方差小，但 3 seeds 不足以做配对检验
   （符号翻转最小 p = .25），正文只能报描述统计。
4. **DrugOOD 官方 split 已接入（v12 更新，§7.25）**：`chembl_29` 全库（4 218 778 217 B）
   已完整下载并校验（`gzip -t` OK，解压 21.7 GB），并用 **DrugOOD 官方仓库的 curator**
   （`external/DrugOOD`，`lbap_core_ic50_scaffold`，seed 12345）在本地重跑，
   产物 `results/drugood/lbap_core_ic50_scaffold.json` 原样保留官方 `split` 与
   `statistics`（141 814 行 → train 22 304 / ood_test 19 709）。三个必须记录的
   等价性判断见 §2 来源表（`smile_legal` 恒执行、IC50 谓词下推、dgl 替身）。
   **仍未闭合的三项**：① 这不是官方发布的**预构建包**，构建环境/依赖版本未记录，
   数值可能有小幅差异，正文应写"按官方 curator 重建"而不是"官方发布版"；
   ② 四个外部基线（DIR/GSAT/CIGA/EERM）是**同骨干忠实复现**（官方 PyG/CIGA 代码与
   py3.13/CPU 不兼容），不是官方实现；③ 训练预算 30 epochs / 22 304 分子，低于官方
   leaderboard 配方，**绝对 AUC 不可与排行榜比较**，只做臂间对照。
   键级标注这一半仍靠 SMARTS 基准（`scripts/build_scope_bench.py`，§7.23）。
