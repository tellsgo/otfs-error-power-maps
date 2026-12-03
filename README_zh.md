# Label-Free Error-Power Maps for Single-Stream MIMO-OTFS Detection with Learned Channel Estimates

English: [README.md](README.md)

Zenodo存档：https://doi.org/10.5281/zenodo.24766919

学习得到的MIMO-OTFS信道估计按均方误差评价，检测器至多用一个标量功率描述它的误差。在只传一路数据流的4×4射线追踪链路上，回归、扩散与线性估计的误差功率集中在二维傅里叶平面相邻的两行上（零频行与第+1行），这个位置在未见城市上不变。在训练城市上离线测得的误差图相对调好的标量模型降低误码率。由第一遍均衡残差逐帧测得的图不需要标签和真实信道，误码率再降一截。


## 目录

| 目录 | 内容 |
|---|---|
| `code/` | 仿真与模型代码（`otfs5/`是公共库，其余是本文的实验脚本） |
| `paths/` | DeepMIMO v3射线追踪路径（9个城市，纽约作为未见城市；使用条款见`paths/README.md`） |
| `configs/runs/` | 本文每个网络的训练配置（原始训练时保存的config.json） |
| `pipeline/` | 一键运行的步骤：`train_run.py`训练，`steps.sh`评估，`check_results.py`对比 |
| `reference_results/` | 论文里数字的出处（原始结果），用于对比你复现的结果 |
| `results/v22/`，`runs_v22/`，`lmmse_v22/` | 运行后生成：结果、网络、LMMSE锚点 |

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
bash run_all.sh weights  # 下载论文训练好的网络（GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

本文共训练5个网络，按每步约0.5秒估计，单卡训练约29 GPU小时，另加锚点构建和评估若干小时；用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占数十GB硬盘。LMMSE锚点按信噪比网格缓存在`lmmse_v22/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。

## 结果与论文的对应

| 论文内容 | 结果文件（`results/v22/`，参考值在`reference_results/`） |
|---|---|
| 误差谱的结构（图，相邻的两行）与单流估计的NMSE | p4_spectra_ss.npz，p4_ss_nmse.json，p4_origin.json |
| 扩散与回归估计的不确定度 | p4_unc.json，p4_unc_b.json，p4_unc_ss.json，p4_unc_ss_v2.json |
| 误差感知合并的权重调参 | p4_r3.json，p4_r3_n2048.json |
| 离线模型：置换与平移对照（16384帧） | p4_r4_n16384.json |
| 离线与在线带模型、分块图，主误码表（16384帧） | p4_r5_n16384.json，p4_r6_n16384.json |
| 逐帧局部图（16384帧） | p4_r7_n16384.json |
| 局部图里的判决错误，取局部图选定的宽度（CPU） | p4_r8_w3.json |
| 4×4信道逐格的秩（为什么只传一路数据流） | rank_stats.json |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- v22（本版，release v1.2）：射线追踪路径的功率是线性值（瓦），`sim.py`现在取其平方根作为幅度。早先的版本把它当作dB，各路径幅度几乎相同。全部网络已重训，全部评估已重跑；`configs/runs/`是新的训练记录。均衡各表每格改用16384帧（`*_n16384.json`），判决错误检查用v22选出的宽度（`p4_r8_w3.json`）。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
