# 已有最终模型的增益归因核对

用户提供 research/task1_final_eval_01，记录 train+val 的 2008/2537。队友 GitHub 新分支 codex/pooled-group-cv-1128 的 f02c099 记录 2006/2537；较早固定选法重训的 Task1 是 1996/2537（见新分支当前状态）。不能用旧 val 成绩与新 test 成绩的差直接估计加数据的收益。

本批不新增拟合或模型 API。读取两个既存 A 模型的参数、文件哈希和已交付预测，固定它们后对同一 test 特征做诊断性推理。先封存两份预测指纹，随后只为配对审计读取用户已经开过的 test 标签。核对原 2008 计分、同集改对/改错、训练结构和画像/情境的覆盖变化。对已评分测试集的复核不能再充当首次盲测，不据此调参、重新选模或启动新模型训练。模型与原始数据留在本机。

新增输出 research/task1_final_comparison_01，复跑使用新的空目录。各模型的参数和源码只记录可公开配置，保持用户模型、预测及原始凭据不变。若队友仅有汇总数据，明确无法做双方逐行比较。

```powershell
D:/codex/python_withai/runs/a79_encoder_assets/venv/Scripts/python.exe -m scripts.audit_task1_final_comparison --task D:/codex/python_withai/data/released_task1.zip --output research/task1_final_comparison_01
```
