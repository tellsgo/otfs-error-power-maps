# Label-Free Error-Power Maps for Equalizing Learned MIMO-OTFS Channel Estimates

English: [README.md](README.md)

学习得到的MIMO-OTFS信道估计有误差，均衡时应该知道误差功率落在哪些频点。论文先离线测出误差功率谱（集中在零频行列的十字形频带），再给出不需要标签、由判决残差在线估计的局部误差功率图，用它做均衡能减少误码，并分析判决错误带来的污染。


## 目录

| 目录 | 内容 |
|---|---|
| `code/` | 仿真与模型代码（`otfs5/`是公共库，其余是本文的实验脚本） |
| `paths/` | DeepMIMO v3射线追踪路径（9个城市，纽约作为未见城市；使用条款见`paths/README.md`） |
| `configs/runs/` | 本文每个网络的训练配置（原始训练时保存的config.json） |
| `pipeline/` | 一键运行的步骤：`train_run.py`训练，`steps.sh`评估，`check_results.py`对比 |
| `reference_results/` | 论文里数字的出处（原始结果），用于对比你复现的结果 |
| `results/v21/`，`runs_v21/`，`lmmse_v21/` | 运行后生成：结果、网络、LMMSE锚点 |

## 环境

需要Linux和NVIDIA GPU（论文结果在RTX PRO 6000 96 GB上得到）。

```
conda create -n otfs python=3.10 -y && conda activate otfs
# 先按 https://pytorch.org 安装与你的CUDA匹配的torch 2.9.1，再：
pip install -r requirements.txt
```

## 一键运行

```
bash run_all.sh smoke    # 先做环境检查：GPU上几分钟；没有GPU时加 OTFS_DEV=cpu，约半小时
bash run_all.sh weights  # 下载论文训练好的网络（166 MB，GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

本文共训练5个网络，按每步约0.5秒估计，单卡训练约29 GPU小时，另加锚点构建和评估若干小时；用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占数十GB硬盘。LMMSE锚点按信噪比网格缓存在`lmmse_v21/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。

## 结果与论文的对应

| 论文内容 | 结果文件（`results/v21/`，参考值在`reference_results/`） |
|---|---|
| 离线误差谱与扩散/回归估计的不确定度 | p4_unc*.json，p4_spectra_ss.npz，p4_ss_nmse.json |
| 误差谱的来源（窗口内与窗口外） | p4_origin.json |
| 均衡实验各表（权重调参、置换与平移对照、频带模型、在线判决残差图、局部图） | p4_r3.json，p4_r3_n2048.json，p4_r4.json，p4_r5.json，p4_r6.json，p4_r7.json |
| 局部图的判决污染（CPU） | p4_r8.json |
| 奇异模能量 | rank_stats.json |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
