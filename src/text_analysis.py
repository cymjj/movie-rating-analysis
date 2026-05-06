# -*- coding: utf-8 -*-

"""

文本分析

功能：
 - 读取 `output/cleaned_comments.csv`
 - 使用 `jieba` 分词并移除停用词
 - 统计高频词(总体与按评分区间)
 - 简单情感打分(优先 SnowNLP,否则词典规则)
 - 输出结果到 `output/c_analysis/`


用法示例：
    python src/text_analysis.py(正常运行)
    python src/text_analysis.py --sample 5000 --topn 50(后面部分的字段可以规定在测试时的使用的样本数量等信息)

"""


import sys
from pathlib import Path
import argparse
import re
import pandas as pd
import jieba
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_stopwords(path=None):
    # 读取停用词表，并兼容多个常见编码，保证团队成员保存方式不同也能正常加载。
    if path is None:
        path = DATA_DIR / 'stopwords.txt'
    encodings = ('utf-8', 'utf-8-sig', 'gbk', 'cp936')
    for enc in encodings:
        try:
            with open(path, 'r', encoding=enc) as f:
                words = [w.strip() for w in f if w.strip()]
            return set(words)
        except Exception:
            continue
    return set()


def segment(text, stopwords, min_len=2, max_len=0):
    # 对文本做 jieba 分词，并过滤停用词、长度过短或纯标点 token。
    segs = jieba.lcut(text)
    tokens = []
    for s in segs:
        t = s.strip()
        if not t:
            continue
        if t in stopwords:
            continue
        l = len(t)
        if l < min_len:
            continue
        if max_len > 0 and l > max_len:
            continue
        if not re.search(r'[\u4e00-\u9fffA-Za-z0-9]', t):
            continue
        # 过滤纯数字token和纯英文token
        if re.fullmatch(r"\d+", t):
            continue
        if re.fullmatch(r"[A-Za-z]+", t):
            continue
        tokens.append(t)
    return tokens


def build_char_phrases(tokens, min_chars=3, max_chars=4):
    # 将相邻 token 拼接成短语，补充单词统计之外的短句特征。
    phrases = []
    if not tokens:
        return phrases
    for n in (2, 3):
        if len(tokens) < n:
            continue
        for i in range(0, len(tokens) - n + 1):
            phrase = ''.join(tokens[i:i + n])
            clen = len(phrase)
            if min_chars <= clen <= max_chars:
                phrases.append(phrase)
    return phrases


def sentiment_score(text, pos_words=None, neg_words=None):
    # 计算评论情感分数：优先用 SnowNLP，缺失时用简易词典法兜底。
    try:
        from snownlp import SnowNLP
        return float(SnowNLP(text).sentiments)
    except Exception:
        pos = pos_words or ['好', '喜欢', '不错', '推荐', '精彩']
        neg = neg_words or ['差', '无聊', '烂', '失望', '糟糕']
        s = 0
        for p in pos:
            if p in text:
                s += 1
        for n in neg:
            if n in text:
                s -= 1
        if s == 0:
            return 0.5
        elif s > 0:
            return min(0.5 + 0.1 * s, 0.99)
        else:
            return max(0.5 + 0.1 * s, 0.01)


def top_n(counter, n=30):
    # 返回词频最高的前 N 项，便于生成 CSV 结果。
    return counter.most_common(n)


def plot_top_words(counter, title, outpath, n=30):
    # 绘制高频词横向柱状图，方便报告展示。
    items = counter.most_common(n)
    if not items:
        return
    words, counts = zip(*items)
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(words))[::-1], counts, color='steelblue')
    plt.yticks(range(len(words))[::-1], words)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()


def _pick_score_col(columns):
    # 在多种常见评分字段名中选择一个可用列。
    # 兼容大小写、前后空格以及不同命名方式
    candidates = ['rating', '评分', 'user_score', 'score']
    # 建立小写映射到原始列名
    col_map = {col.strip().lower(): col for col in columns}
    for c in candidates:
        if c in col_map:
            return col_map[c]
    # 回退：查找包含关键词的列名
    for col in columns:
        low = col.strip().lower()
        if 'score' in low or 'rating' in low or '评分' in low:
            return col
    return None


def _parse_score(score):
    try:
        return float(score) if score is not None and not pd.isna(score) else None
    except Exception:
        return None


def _score_bucket(score_f):
    if score_f is None:
        return 'unknown'
    if score_f >= 4:
        return 'high'
    if score_f >= 3:
        return 'medium'
    return 'low'


def analyze_comments_pandas(comments, stopwords, pos_words, neg_words, args):
    # pandas 版本：逐行处理评论并返回词频与情感结果。
    all_counter = Counter()
    bucket_counters = defaultdict(Counter)
    sentiments = []

    score_col = _pick_score_col(comments.columns)

    for _, row in comments.iterrows():
        text = str(row.get('cleaned_text') or row.get('CONTENT') or '')
        if not text or len(text) < 2:
            continue
        if len(text) > 2000:
            text = text[:2000]

        segs = segment(text, stopwords, min_len=args.min_len, max_len=args.max_len)
        if args.include_phrases:
            segs += build_char_phrases(segs, min_chars=args.phrase_min_chars, max_chars=args.phrase_max_chars)
        all_counter.update(segs)

        score = row.get(score_col) if score_col else None
        score_f = _parse_score(score)
        bucket = _score_bucket(score_f)
        bucket_counters[bucket].update(segs)

        s = sentiment_score(text, pos_words=pos_words, neg_words=neg_words)
        sentiments.append({
            'comment_id': row.get('ID') or row.get('comment_id'),
            'movieid': row.get('MOVIEID') or row.get('movieid'),
            'text': text,
            'sentiment': s,
            'bucket': bucket,
            'score': score_f
        })

    return all_counter, bucket_counters, sentiments


def analyze_comments_spark(comments_path, stopwords, pos_words, neg_words, args):
    # Spark：使用 RDD 分区处理评论，最后汇总为与 pandas 流程相同的数据结构。
    try:
        from pyspark.sql import SparkSession
    except Exception as e:
        raise RuntimeError('当前环境未安装 pyspark,无法使用 Spark 引擎。') from e

    spark = SparkSession.builder.appName('comment_text_analysis').master('local[*]').getOrCreate()
    sc = spark.sparkContext

    stopwords_bc = sc.broadcast(stopwords)
    pos_words_bc = sc.broadcast(pos_words)
    neg_words_bc = sc.broadcast(neg_words)

    sdf = spark.read.csv(str(comments_path), header=True, inferSchema=True)
    if args.sample and args.sample > 0:
        sdf = sdf.limit(args.sample)

    score_col = _pick_score_col(sdf.columns)

    def process_partition(rows):
        sw = stopwords_bc.value
        pw = pos_words_bc.value
        nw = neg_words_bc.value
        for row in rows:
            data = row.asDict(recursive=True)
            text = str(data.get('cleaned_text') or data.get('CONTENT') or '')
            if not text or len(text) < 2:
                continue
            if len(text) > 2000:
                text = text[:2000]

            segs = segment(text, sw, min_len=args.min_len, max_len=args.max_len)
            if args.include_phrases:
                segs += build_char_phrases(segs, min_chars=args.phrase_min_chars, max_chars=args.phrase_max_chars)

            score = data.get(score_col) if score_col else None
            score_f = _parse_score(score)
            bucket = _score_bucket(score_f)
            s = sentiment_score(text, pos_words=pw, neg_words=nw)

            yield {
                'tokens': segs,
                'bucket': bucket,
                'comment_id': data.get('ID') or data.get('comment_id'),
                'movieid': data.get('MOVIEID') or data.get('movieid'),
                'text': text,
                'sentiment': s,
                'score': score_f,
            }

    result_rdd = sdf.rdd.mapPartitions(process_partition).cache()

    all_counts = result_rdd.flatMap(lambda r: ((t, 1) for t in r['tokens'])) \
        .reduceByKey(lambda a, b: a + b).collect()
    all_counter = Counter(dict(all_counts))

    bucket_token_counts = result_rdd.flatMap(
        lambda r: (((r['bucket'], t), 1) for t in r['tokens'])
    ).reduceByKey(lambda a, b: a + b).collect()
    bucket_counters = defaultdict(Counter)
    for (bucket, token), cnt in bucket_token_counts:
        bucket_counters[bucket][token] = cnt

    sentiments = result_rdd.map(
        lambda r: {
            'comment_id': r['comment_id'],
            'movieid': r['movieid'],
            'text': r['text'],
            'sentiment': r['sentiment'],
            'bucket': r['bucket'],
            'score': r['score'],
        }
    ).collect()

    spark.stop()
    return all_counter, bucket_counters, sentiments


def compute_and_plot_correlation(sent_df, out_dir):
    """
    计算评论级别和电影级别的情感得分与用户评分之间的相关性，并生成散点图与回归线。
    输入:
      - sent_df: 包含列 `sentiment` 和 `score`（数值）的 DataFrame
      - out_dir: 输出目录 Path
    输出文件：
      - sentiment_score_correlation.csv : 包含 pearson 和 spearman 相关系数
      - sentiment_vs_score.png : 评论级别散点图（情感得分 vs 用户评分）
      - movie_mean_sentiment_vs_score.png : 电影均值级别散点图
    """
    # 评论级别：只保留同时存在情感得分和数值评分的行
    df = sent_df.dropna(subset=['sentiment', 'score']).copy()
    if not df.empty:
        pearson = df['sentiment'].corr(df['score'], method='pearson')
        spearman = df['sentiment'].corr(df['score'], method='spearman')
    else:
        pearson = None
        spearman = None

    # 电影均值级别：按 movieid 汇总情感和评分的均值
    movie_means = None
    movie_corr_pearson = None
    movie_corr_spearman = None
    if 'movieid' in sent_df.columns:
        movie_means = sent_df.dropna(subset=['sentiment', 'score']).groupby('movieid').agg({'sentiment': 'mean', 'score': 'mean'}).reset_index()
        if not movie_means.empty:
            movie_corr_pearson = movie_means['sentiment'].corr(movie_means['score'], method='pearson')
            movie_corr_spearman = movie_means['sentiment'].corr(movie_means['score'], method='spearman')

    # 保存相关系数结果
    corr_rows = [{
        'level': 'comment', 'pearson': pearson, 'spearman': spearman
    }]
    if movie_means is not None:
        corr_rows.append({'level': 'movie_mean', 'pearson': movie_corr_pearson, 'spearman': movie_corr_spearman})
    pd.DataFrame(corr_rows).to_csv(out_dir / 'sentiment_score_correlation.csv', index=False, encoding='utf-8-sig')

    # 绘制评论级别散点图并拟合一条回归线
    if not df.empty:
        plt.figure(figsize=(6,4))
        plt.scatter(df['score'], df['sentiment'], alpha=0.4, color='tab:blue')
        # 回归线
        try:
            coeffs = np.polyfit(df['score'].astype(float), df['sentiment'].astype(float), 1)
            xs = np.linspace(min(df['score']), max(df['score']), 100)
            ys = np.polyval(coeffs, xs)
            plt.plot(xs, ys, color='red', linewidth=1)
        except Exception:
            pass
        plt.xlabel('评分')
        plt.ylabel('情感得分 (0-1)')
        plt.title(f'评论级别: sentiment vs score (pearson={pearson:.3f}' if pearson is not None else '评论级别: sentiment vs score')
        plt.tight_layout()
        plt.savefig(out_dir / 'sentiment_vs_score.png', dpi=150, bbox_inches='tight')
        plt.close()
    # 绘制电影均值级别散点图
    if movie_means is not None and not movie_means.empty:
        plt.figure(figsize=(6,4))
        plt.scatter(movie_means['score'], movie_means['sentiment'], alpha=0.7, color='tab:green')
        try:
            coeffs = np.polyfit(movie_means['score'].astype(float), movie_means['sentiment'].astype(float), 1)
            xs = np.linspace(min(movie_means['score']), max(movie_means['score']), 100)
            ys = np.polyval(coeffs, xs)
            plt.plot(xs, ys, color='red', linewidth=1)
        except Exception:
            pass
        plt.xlabel('电影均分')
        plt.ylabel('电影均情感得分')
        title = f'电影均值级别: mean sentiment vs mean score (pearson={movie_corr_pearson:.3f})' if movie_corr_pearson is not None else '电影均值级别: mean sentiment vs mean score'
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / 'movie_mean_sentiment_vs_score.png', dpi=150, bbox_inches='tight')
        plt.close()

def _set_chinese_font():
    # 自动选择可用中文字体，避免图表中文显示成方框。
    candidates = ['Microsoft YaHei', 'Microsoft YaHei UI', 'SimHei', 'STHeiti', 'Heiti TC']
    available = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in available:
            matplotlib.rcParams['font.sans-serif'] = [c]
            matplotlib.rcParams['axes.unicode_minus'] = False
            #print(f'使用中文字体: {c}')
            return
    # 若无候选字体，保持默认并尝试禁用负号替代问题
    matplotlib.rcParams['axes.unicode_minus'] = False
    print('未找到常见中文字体，保留默认字体')

_set_chinese_font()


def main(args):
    # 主流程：读取评论、分词统计、情感分析，并把 CSV/PNG 输出到结果目录。
    comments_path = OUTPUT_DIR / 'cleaned_comments.csv'
    out_dir = OUTPUT_DIR / 'c_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not comments_path.exists():
        print(f"缺少文件: {comments_path}，请先运行清洗脚本生成 cleaned_comments.csv")
        sys.exit(1)

    stopwords = load_stopwords(args.stopwords)
    pos_words = []
    neg_words = []
    try:
        with open(DATA_DIR / 'pos_words.txt', 'r', encoding='utf-8') as f:
            pos_words = [w.strip() for w in f if w.strip()]
    except Exception:
        pass
    try:
        with open(DATA_DIR / 'neg_words.txt', 'r', encoding='utf-8') as f:
            neg_words = [w.strip() for w in f if w.strip()]
    except Exception:
        pass

    print('开始分词与统计...')
    if args.engine == 'spark':
        try:
            all_counter, bucket_counters, sentiments = analyze_comments_spark(
                comments_path, stopwords, pos_words, neg_words, args
            )
            print('已使用 Spark 引擎完成文本处理。')
        except Exception as e:
            print(f'警告: Spark 引擎不可用，回退到 pandas。原因: {e}')
            comments = pd.read_csv(comments_path, encoding='utf-8-sig')
            if args.sample and args.sample > 0:
                comments = comments.head(args.sample)
            all_counter, bucket_counters, sentiments = analyze_comments_pandas(
                comments, stopwords, pos_words, neg_words, args
            )
    else:
        comments = pd.read_csv(comments_path, encoding='utf-8-sig')
        if args.sample and args.sample > 0:
            comments = comments.head(args.sample)
        all_counter, bucket_counters, sentiments = analyze_comments_pandas(
            comments, stopwords, pos_words, neg_words, args
        )


    top_overall = top_n(all_counter, n=args.topn)
    pd.DataFrame(top_overall, columns=['word', 'count']).to_csv(out_dir / 'top_words_overall.csv', index=False, encoding='utf-8-sig')

    rows = []
    for b, c in bucket_counters.items():
        for w, cnt in c.most_common(args.topn):
            rows.append({'bucket': b, 'word': w, 'count': cnt})
    pd.DataFrame(rows).to_csv(out_dir / 'top_words_by_bucket.csv', index=False, encoding='utf-8-sig')

    sent_df = pd.DataFrame(sentiments)
    sent_df.to_csv(out_dir / 'sentiment_results.csv', index=False, encoding='utf-8-sig')

    # 输出柱状图和情感分布图，供报告直接引用。
    print('生成可视化图表...')
    plot_top_words(all_counter, '总体高频词', out_dir / 'top_words_overall.png', n=args.topn)
    for b in ['high', 'medium', 'low', 'unknown']:
        plot_top_words(bucket_counters[b], f'{b} 评分区间高频词', out_dir / f'top_words_{b}.png', n=args.topn)


    if not sent_df.empty:
        plt.figure(figsize=(6,4))
        plt.hist(sent_df['sentiment'].dropna(), bins=20, color='coral', edgecolor='black')
        plt.title('评论情感分布')
        plt.xlabel('情感得分 (0-1)')
        plt.ylabel('评论数')
        plt.tight_layout()
        plt.savefig(out_dir / 'sentiment_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        movies_sent = sent_df.groupby('movieid').agg({'sentiment': 'mean'}).reset_index()
        movies_sent.to_csv(out_dir / 'movie_sentiment_mean.csv', index=False, encoding='utf-8-sig')

    # 相关性分析输出
    compute_and_plot_correlation(sent_df, out_dir)

    print(f'文本分析完成，结果保存在 {out_dir} 目录')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', choices=['spark', 'pandas'], default='spark', help='处理引擎:spark 或 pandas(默认 spark)')
    parser.add_argument('--stopwords', help='停用词文件路径 (优先使用 data/stopwords.txt)')
    parser.add_argument('--topn', type=int, default=30, help='高频词数量')
    parser.add_argument('--sample', type=int, default=0, help='只处理前 N 条评论（用于快速测试）')
    parser.add_argument('--min-len', type=int, default=1, help='统计词最小长度，默认 1(包含单字)')
    parser.add_argument('--max-len', type=int, default=0, help='统计词最大长度,0 表示不限制')
    parser.add_argument('--include-phrases', action='store_true', default=True, help='是否同时统计连续词拼接得到的 3-4 字短语（默认开启）')
    parser.add_argument('--phrase-min-chars', type=int, default=3, help='短语最小字数(include-phrases 时生效)')
    parser.add_argument('--phrase-max-chars', type=int, default=4, help='短语最大字数(include-phrases 时生效)')
    args = parser.parse_args()
    main(args)

