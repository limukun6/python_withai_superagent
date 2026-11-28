# 原训练集和指定验证集从第一轮共同参与选模

可选训练模式 `grouped-crossfit` 接在统一入口上。一个候选要重新训练五次。每次四份训练、一份预测，轮换后，每一行都获得一条来自没用过这行及同组样本的模型的预测。Agent 根据这些预测和任务规定的指标安排下一轮，选定方法和可能的融合权重，再用全部获准数据重训。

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

## 复用

在本分支仓库根目录可以直接处理课程发布的任一原包。打包工具只打开 README、训练和指定验证成员。若数据已整理成一个合并后的纯训练包，可以从第二条开始。

```sh
python -m scripts.run_pooled_group_study pool --source released.zip --destination pooled-training.zip
python -m unified_agent train pooled-training.zip --run-dir pooled-run --weights-dir weights \
  --feedback-reflection grouped-crossfit --task-interpretation fallback --fit-limit 105 --time-limit 7200
python -m unified_agent predict queries.zip --run-dir pooled-run --weights-dir weights --output predictions.csv
```

`weights` 为模型可访问的本地预训练资源目录，`queries.zip` 为单独的无标签待预测输入。前一条打包命令支持这两道发布题的文件布局。分组和选模逻辑根据数据特点与实际反馈运行。时间顺序类任务需要采用对应的时间切分。完整对照实验的 `prepare` 和 `all` 子命令接收原先隔离的训练包、验证包、公共权重和可选依赖环境，保留每一轮拟合与预测记录。[预登记方案](../research/pooled_group_cv_1128/protocol.json) · [实验入口](../scripts/run_pooled_group_study.py)
