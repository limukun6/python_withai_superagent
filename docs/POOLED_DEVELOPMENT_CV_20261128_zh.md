# 原训练集和指定验证集从第一轮共同参与选模

可选训练模式 `grouped-crossfit` 接在统一入口上。这两道题的每个候选都重新训练五次。每次四份训练、一份预测，轮换后，每一行都获得一条来自没用过这行及同组样本的模型的预测。Agent 根据这些预测和任务规定的指标安排下一轮，选定方法和可能的融合权重，再用全部获准数据重训。

## 合并与划分

| 数据用途 | Task1 优惠券 | Task2 标题 |
| --- | ---: | ---: |
| 原训练集 | 8,117 | 8,301 |
| 加入的指定验证集 | 2,030 | 940 |
| 全量交付模型可用 | 10,147 | 9,241 |
| 对照实验的外层评估题 | 1,960 | 1,832 |
| 两种对照最后实际训练的行数 | 8,187 | 7,409 |

Task1 自动识别经常一起重复的 12 项属性，以这个组合分组。数据没有提供个人 ID，分组能隔开已识别的组合，不能证明不同组合一定对应不同的人。Task2 把共用标题的题连成一组，包括经第三个标题间接连起来的题。检测使用统一大小写、空白后的标题文本，语义相似的改写仍可能跨组。只有外层评估题的分数用于比较两种选模流程。合并后的原指定验证集已参与学习，其历史成绩须单独保留。

两边使用相同的外层评估题、候选生成策略、算力配置和拟合上限。对照在外层训练数据中仅用原训练行挑选，选定后才加入指定验证行重训。实验组在同一批数据中从第一轮就把两种来源放在一起。另从头独立运行一次全量模式，生成可部署的模型。Agent 看不到数据来源标记和外层答案。两道题的三条运行均封存后，评分程序才打开两份外层答案。全量模型已学过外层题，所以只报告它的折外成绩和独立加载验证。

## 同一批封存题上的成绩

| 任务 | 仅在最后重训时加入 | 从第一轮就加入 | 改对 / 改错 | 净变化 | 按组重抽样 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Task1 | 1,372 / 1,960（70.00%） | 1,387 / 1,960（70.77%） | 98 / 83 | +15 题，+0.77 个百分点 | −0.70 至 +2.14 个百分点 |
| Task2 | 1,313 / 1,832（71.67%） | 1,345 / 1,832（73.42%） | 70 / 38 | +32 题，+1.75 个百分点 | +0.65 至 +2.86 个百分点 |

Task1 把 111 个属性组合整组封存。提前加入验证数据后，Agent 从一棵浅树转向三种树模型的融合。这次多答对了 15 题，区间仍容许小幅下降。Task2 把 1,403 组标题整组封存。对照组选了 all-mpnet-base-v2，实验组选了这个模型、BGE-small 和基于 GTE-base 的相似标题对投票，权重依次为 56.25%、18.75%、25%。在这批题上，后两者带来的纠错多于新增错误。区间由同一封存划分内 2,000 次按组重抽样得到。换一批任务或时间段仍需新的独立证据。[逐组对照汇总](../research/pooled_group_cv_1128/results.json)

## 交付模型与背题对照

| 全量模式 | Agent 自选并重新训练的模型 | 五折未见题正确率 | 只记原题的查表规则 |
| --- | --- | ---: | ---: |
| Task1，10,147 行 | 属性对齐 CatBoost 75%，常规八层 CatBoost 25% | 7,314 / 10,147（72.08%） | 5,768 / 10,147（56.84%） |
| Task2，9,241 行 | GTE-base 37.5%，all-mpnet-base-v2 37.5%，BGE-small 25% | 6,871 / 9,241（74.35%） | 4,582 / 9,241（49.58%） |

查表规则把完全相同的输入对应到最常见的答案。如果在已经学过的题上评分，Task1 可得 99.35%，Task2 可得 100%。按本轮五折评分时，对两道任务各自的全部样本逐行查找，同折训练数据里命中原题的行数均为 0。查表规则每次只能猜该折训练数据中的多数类。表中的 Agent 成绩也来自未参与该次拟合的行，但它用这些分数选过方法。衡量整套选模流程的依据是上表单独封存的开发题。历史指定验证和上一轮正式测试仍各自对应原先的题与模型。[查表对照](../research/pooled_group_cv_1128/memorisation_diagnostic.json)

两题共运行六条自主路径，完成 50 个候选的完整五折，失败候选为 0。实际 265 次本地拟合，包括 250 次候选五折训练、13 次所选组件重训和 2 次对照组固定方法后的等量重训。每条路径的搜索上限是 105 次。另用一个独立的小型多分类样例验证统一入口，实际 11 次拟合。模型 API 调用和新增 API 费用均为 0。两个全量模型分别保存于实验输出目录下的 `a/full_pool/run`、`b/full_pool/run`。各自在独立进程中重现 32 条仅含特征的预测。正式测试数据和 H2 均未用于本轮。[实际拟合及交付记录](../research/pooled_group_cv_1128/completion.json)

六条训练路径采用版本 `26a5abc` 的选模代码。后续版本 `fd045c9` 在选融合时额外检查剩余拟合次数能否交付所有成员。以实验实际的逐轮预留量计算，每次选模至少还能多容纳 57 次拟合，所以该条件在这六条实测路径中均不会排除任何选项。新版本对两份全量模型各重放 32 条输入，输出文件与实测版本逐字节一致。19 项相关回归检查通过。[跨版本重载](../research/pooled_group_cv_1128/release_reloads.json) · [入口与打包检查](../research/pooled_group_cv_1128/checks.json)

## 复用

在本分支仓库根目录可以直接处理课程发布的任一原包。打包工具只打开 README、训练和指定验证成员。若数据已整理成一个合并后的纯训练包，可以从第二条开始。

```sh
python -m scripts.run_pooled_group_study pool --source released.zip --destination pooled-training.zip
python -m unified_agent train pooled-training.zip --run-dir pooled-run --weights-dir weights \
  --feedback-reflection grouped-crossfit --task-interpretation fallback --fit-limit 105 --time-limit 7200
python -m unified_agent predict queries.zip --run-dir pooled-run --weights-dir weights --output predictions.csv
```

`weights` 为模型可访问的本地预训练资源目录，`queries.zip` 为单独的无标签待预测输入。前一条打包命令支持这两道发布题的文件布局。分组和选模逻辑根据数据特点与实际反馈运行。独立组较少时可减至两到四折，每折仍须覆盖所有类别。时间顺序类任务需要采用对应的时间切分。完整对照实验的 `prepare` 和 `all` 子命令接收原先隔离的训练包、验证包、公共权重和可选依赖环境，保留每一轮拟合与预测记录。[预登记方案](../research/pooled_group_cv_1128/protocol.json) · [实验入口](../scripts/run_pooled_group_study.py)

```sh
python -m scripts.run_pooled_group_study prepare --out study --previous previous-isolated-inputs
python -m scripts.run_pooled_group_study all --out study --weights weights --bank frozen-text-vectors --runtime optional-runtime
python -m scripts.run_pooled_group_study complete --out study
```
