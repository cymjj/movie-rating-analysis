# C 部分：文本分析与情感挖掘

## 概述
本部分基于 A 同学清洗得到的 `output/cleaned_comments.csv`，实现针对评论文本的分词、停用词过滤、短语构建、词频统计与情感得分计算。目标是从文本层面量化用户口碑、揭示不同评分群体的关注点差异，并评估文本情感与数值评分的一致性。
核心实现位于：`src/text_analysis.py`。


## 处理流程与设计
1. 输入读取
- 使用 `pandas` 读取 `output/cleaned_comments.csv`（含 `MOVIEID, CONTENT, cleaned_text, RATING` 等字段）。在 Spark 模式下使用 `pyspark` 的 `SparkSession` 与广播变量以扩展到大规模数据处理场景。

2. 文本预处理
- 清洗后的 `cleaned_text` 为主要分析对象（已完成 HTML/URL/特殊符号移除与空格归一化）。
- 统一编码为 UTF-8 处理，脚本支持从不同编码的停用词文件中自动检测与加载。

3. 停用词与分词
- 停用词文件：`data/stopwords.txt`，脚本 `load_stopwords` 支持多编码尝试。
- 分词工具：`jieba`；词长与最小词频可配置（命令行参数）。

4. 短语构建
- 对常见短语（2-3 词或 3-4 字）进行拼接以保留语义完整性（可选）。

5. 词频统计
- 生成总体高频词表与按评分区间（高/中/低/未知）划分的高频词表，输出 CSV 与可视化图表。

6. 情感分析
- 优先使用 `snownlp` 对中文句子打分（0-1），若 `snownlp` 不可用，则使用内置情感词典回退：`data/pos_words.txt` / `data/neg_words.txt`（已去重并保存为 UTF-8）进行基于词典的规则打分。

7. 相关性分析
- 计算评论级与电影均值级的 Pearson 与 Spearman 相关系数，并导出结果用于定量报告。


## 主要脚本与文件
- `src/text_analysis.py`：主程序，支持两种引擎：`--engine spark` 或 `--engine pandas`（默认为 spark，若环境不满足将自动回退 pandas）。
- 停用词文件：`data/stopwords.txt`
- 情感词典（回退用）：`data/pos_words.txt`, `data/neg_words.txt`


## 输出文件与含义
所有输出位于 `output/c_analysis/`。主要文件如下：

- `top_words_overall.csv` / `top_words_overall.png`：总体高频词表与图示，列示 `word, count, rank`，用于展示评论总体关注点。
- `top_words_by_bucket.csv` / `top_words_high.png`, `top_words_medium.png`, `top_words_low.png`,`top_words_unknown.png`：按评分区间（高/中/低/未知）统计的词频表与可视化图，列含 `bucket, word, count, rank`，用于比较不同评分群体的差异。
- `sentiment_results.csv`：逐条评论情感得分，常见列 `comment_id, movie_id, rating, cleaned_text, sentiment_score`（0.0-1.0，越大越积极）。
- `movie_sentiment_mean.csv`：每部电影的平均情感与评论数，常见列 `movie_id, title, avg_sentiment, comment_count`。
- `sentiment_distribution.png`：情感分数分布图（直方图），用于观察情感分数的整体形态。
- `sentiment_vs_score.png`：评论级别情感分数与评分的散点图（含回归/趋势线），用于检视情感与评分一致性。
- `movie_mean_sentiment_vs_score.png`：按电影均值绘制的平均情感与电影评分关系图，评估大尺度上的一致性。
- `sentiment_score_correlation.csv`：量化的相关性结果，包含评论级与电影均值级的 Pearson 与 Spearman 相关系数及 p-value，便于在报告中引用。

## 运行方式

示例：

```powershell
# 安装依赖（可选安装 pyspark）
python -m pip install -U pip
python -m pip install jieba snownlp matplotlib pandas numpy
# 若需 Spark：
python -m pip install pyspark

# 运行方式，默认使用 Spark ，脚本会在检测不到 pyspark 或 Java 时回退到 pandas
python -u src\text_analysis.py 

```

## 关键发现

- 文本情感总体分布偏向正面，但评论的情感与用户评分并非完全一致，部分高评分评论仍含中性或负面用语。
- 不同评分区间的高频词显著不同：高评分评论更多出现“感人/推荐/经典”等褒义词，低评分评论更多出现“失望/剧情/拖沓”等负面或描述性词汇。
- 电影均值情感与电影评分在群体层面呈弱到中等正相关（示例 Pearson ≈ 0.15），说明文本情感可作为评分的补充信号，但并非完全替代。

注：以上结论依赖当前样本与情感模型设定，若替换情感词典或调整分词策略，结果可能发生变化。


## 输出交付清单

- 脚本：`src/text_analysis.py`
- 停用词与词典：`data/stopwords.txt`, `data/pos_words.txt`, `data/neg_words.txt`
- 输出：`output/c_analysis/*.csv`, `output/c_analysis/*.png`

---

