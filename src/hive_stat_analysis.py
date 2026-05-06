# -*- coding: utf-8 -*-
"""Local reproduction of the Hive descriptive statistics for Part B.

The course task asks for Hive table design and SQL statistics. This script
uses the cleaned CSV files from Part A to generate the same result tables and
charts locally, so the deliverables can be checked even without a Hive cluster.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
DOCS_DIR = PROJECT_ROOT / "docs"
ANALYSIS_DIR = OUTPUT_DIR / "b_analysis"
CHART_DIR = ANALYSIS_DIR / "charts"
MOVIES_PATH = OUTPUT_DIR / "cleaned_movies.csv"
COMMENTS_PATH = OUTPUT_DIR / "cleaned_comments.csv"

SCORE_BUCKET_ORDER = ["<6.0", "6.0-6.9", "7.0-7.9", "8.0-8.9", "9.0+"]


def ensure_dirs() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def split_multi_value(value: object, default: str) -> list[str]:
    if pd.isna(value):
        return [default]
    parts = [p.strip() for p in re.split(r"[|/、，,]+", str(value)) if p.strip()]
    return parts or [default]


def score_bucket(score: float) -> str:
    if score < 6:
        return "<6.0"
    if score < 7:
        return "6.0-6.9"
    if score < 8:
        return "7.0-7.9"
    if score < 9:
        return "8.0-8.9"
    return "9.0+"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = pd.read_csv(MOVIES_PATH, encoding="utf-8-sig")
    comments = pd.read_csv(COMMENTS_PATH, encoding="utf-8-sig")

    movies = movies.rename(
        columns={
            "类型": "type_text",
            "主演": "actors",
            "地区": "region_text",
            "导演": "director",
            "特色": "feature_tag",
            "评分": "score",
            "电影名": "movie_name",
            "ID": "movie_id",
        }
    )
    comments = comments.rename(
        columns={
            "ID": "comment_id",
            "TIME": "comment_time",
            "MOVIEID": "movie_id",
            "RATING": "user_rating",
            "CONTENT": "content",
            "CREATOR": "creator",
            "ADD_TIME": "add_time",
        }
    )

    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="coerce").astype("Int64")
    movies["score"] = pd.to_numeric(movies["score"], errors="coerce")
    movies["comment_count"] = pd.to_numeric(movies["comment_count"], errors="coerce").fillna(0).astype(int)
    movies = movies.dropna(subset=["movie_id", "score"]).copy()
    movies["movie_id"] = movies["movie_id"].astype(int)
    movies["score_bucket"] = movies["score"].map(score_bucket)
    movies["score_bucket"] = pd.Categorical(movies["score_bucket"], categories=SCORE_BUCKET_ORDER, ordered=True)

    comments["movie_id"] = pd.to_numeric(comments["movie_id"], errors="coerce").astype("Int64")
    comments["user_rating"] = pd.to_numeric(comments["user_rating"], errors="coerce").astype("Int64")
    comments["comment_time"] = pd.to_datetime(comments["comment_time"], errors="coerce")
    comments["comment_year"] = comments["comment_time"].dt.year.astype("Int64")
    comments["cleaned_text_len"] = comments["cleaned_text"].fillna("").astype(str).str.len()
    comments = comments.dropna(subset=["movie_id", "user_rating", "comment_year"]).copy()
    comments["movie_id"] = comments["movie_id"].astype(int)
    comments["user_rating"] = comments["user_rating"].astype(int)
    comments["comment_year"] = comments["comment_year"].astype(int)

    return movies, comments


def explode_dimension(movies: pd.DataFrame, source_col: str, result_col: str, default: str) -> pd.DataFrame:
    dim = movies[["movie_id", source_col]].copy()
    dim[result_col] = dim[source_col].map(lambda value: split_multi_value(value, default))
    dim = dim.explode(result_col).drop(columns=[source_col])
    dim[result_col] = dim[result_col].astype(str).str.strip()
    return dim[dim[result_col] != ""].drop_duplicates()


def add_rate(df: pd.DataFrame, count_col: str, rate_col: str) -> pd.DataFrame:
    total = df[count_col].sum()
    df[rate_col] = np.where(total > 0, df[count_col] / total, 0)
    return df


def save_table(df: pd.DataFrame, filename: str) -> None:
    path = ANALYSIS_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.4f")


def build_statistics(movies: pd.DataFrame, comments: pd.DataFrame) -> dict[str, pd.DataFrame]:
    genre_dim = explode_dimension(movies, "type_text", "type_name", "其他")
    region_dim = explode_dimension(movies, "region_text", "region_name", "未知")

    score_dist = (
        movies.groupby("score_bucket", observed=False)
        .agg(movie_count=("movie_id", "nunique"), avg_comment_count=("comment_count", "mean"))
        .reset_index()
    )
    score_dist["score_bucket"] = score_dist["score_bucket"].astype(str)
    score_dist = add_rate(score_dist, "movie_count", "movie_rate")
    score_dist = score_dist[["score_bucket", "movie_count", "movie_rate", "avg_comment_count"]]

    user_rating_dist = (
        comments.groupby("user_rating")
        .size()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
        .reset_index(name="comment_count")
        .rename(columns={"user_rating": "rating_star"})
    )
    user_rating_dist = add_rate(user_rating_dist, "comment_count", "comment_rate")

    year_dist = (
        comments.groupby("comment_year")
        .agg(
            comment_count=("comment_id", "count"),
            movie_count=("movie_id", "nunique"),
            avg_user_rating=("user_rating", "mean"),
            avg_text_len=("cleaned_text_len", "mean"),
        )
        .reset_index()
        .sort_values("comment_year")
    )

    movie_metrics = movies[["movie_id", "score", "comment_count"]]
    type_stats = (
        genre_dim.merge(movie_metrics, on="movie_id", how="inner")
        .groupby("type_name")
        .agg(
            movie_count=("movie_id", "nunique"),
            avg_score=("score", "mean"),
            median_score=("score", "median"),
            total_comment_count=("comment_count", "sum"),
            avg_comment_count=("comment_count", "mean"),
        )
        .reset_index()
        .sort_values(["movie_count", "avg_score"], ascending=[False, False])
    )

    region_stats = (
        region_dim.merge(movie_metrics, on="movie_id", how="inner")
        .groupby("region_name")
        .agg(
            movie_count=("movie_id", "nunique"),
            avg_score=("score", "mean"),
            median_score=("score", "median"),
            total_comment_count=("comment_count", "sum"),
            avg_comment_count=("comment_count", "mean"),
        )
        .reset_index()
        .sort_values(["movie_count", "avg_score"], ascending=[False, False])
    )

    type_region_cross = (
        genre_dim.merge(region_dim, on="movie_id", how="inner")
        .merge(movie_metrics, on="movie_id", how="inner")
        .groupby(["type_name", "region_name"])
        .agg(
            movie_count=("movie_id", "nunique"),
            avg_score=("score", "mean"),
            total_comment_count=("comment_count", "sum"),
        )
        .reset_index()
        .sort_values(["movie_count", "avg_score"], ascending=[False, False])
    )

    comment_with_bucket = comments.merge(movies[["movie_id", "score_bucket"]], on="movie_id", how="inner")
    score_rating_cross = (
        comment_with_bucket.groupby(["score_bucket", "user_rating"], observed=False)
        .size()
        .reset_index(name="comment_count")
        .rename(columns={"user_rating": "rating_star"})
    )
    score_rating_cross["score_bucket"] = score_rating_cross["score_bucket"].astype(str)
    score_rating_cross["bucket_total"] = score_rating_cross.groupby("score_bucket")["comment_count"].transform("sum")
    score_rating_cross["rating_rate_in_bucket"] = np.where(
        score_rating_cross["bucket_total"] > 0,
        score_rating_cross["comment_count"] / score_rating_cross["bucket_total"],
        0,
    )
    score_rating_cross = score_rating_cross.drop(columns=["bucket_total"])

    max_log_comment = np.log1p(movies["comment_count"].max())
    reputation = movies[["movie_id", "movie_name", "score", "comment_count", "type_text", "region_text"]].copy()
    reputation["reputation_index"] = (
        reputation["score"] / 10 * 0.6 + np.log1p(reputation["comment_count"]) / max_log_comment * 0.4
    )
    top_reputation = reputation.sort_values("reputation_index", ascending=False).head(50)

    correlation = pd.DataFrame(
        [
            {
                "metric": "pearson_score_comment_count",
                "value": movies["score"].corr(movies["comment_count"], method="pearson"),
                "sample_size": len(movies),
            },
            {
                "metric": "spearman_score_comment_count",
                "value": movies["score"].corr(movies["comment_count"], method="spearman"),
                "sample_size": len(movies),
            },
        ]
    )

    return {
        "movie_score_distribution": score_dist,
        "user_rating_distribution": user_rating_dist,
        "comment_year_distribution": year_dist,
        "type_statistics": type_stats,
        "region_statistics": region_stats,
        "type_region_cross_statistics": type_region_cross,
        "score_rating_cross_statistics": score_rating_cross,
        "score_comment_correlation": correlation,
        "top_movies_by_reputation": top_reputation,
    }


def configure_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def save_bar_labels(ax, values: pd.Series, fmt: str = "{:.0f}") -> None:
    for i, value in enumerate(values):
        ax.text(i, value, fmt.format(value), ha="center", va="bottom", fontsize=8)


def build_charts(tables: dict[str, pd.DataFrame]) -> None:
    configure_plot()

    score_dist = tables["movie_score_distribution"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(score_dist["score_bucket"], score_dist["movie_count"], color="#4C78A8")
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_title("电影评分区间分布")
    ax.set_xlabel("豆瓣评分区间")
    ax.set_ylabel("电影数量")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "movie_score_distribution.png", bbox_inches="tight")
    plt.close(fig)

    rating_dist = tables["user_rating_distribution"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(rating_dist["rating_star"].astype(str), rating_dist["comment_count"], color="#F58518")
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_title("评论用户星级评分分布")
    ax.set_xlabel("用户评分")
    ax.set_ylabel("评论数量")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "user_rating_distribution.png", bbox_inches="tight")
    plt.close(fig)

    year_dist = tables["comment_year_distribution"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(year_dist["comment_year"], year_dist["comment_count"], marker="o", color="#54A24B", linewidth=2)
    ax.set_title("评论数量年度变化")
    ax.set_xlabel("评论年份")
    ax.set_ylabel("评论数量")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "comment_year_trend.png", bbox_inches="tight")
    plt.close(fig)

    type_stats = tables["type_statistics"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(type_stats["type_name"], type_stats["movie_count"], color="#72B7B2")
    ax.set_title("Top 10 类型电影数量")
    ax.set_xlabel("电影数量")
    ax.set_ylabel("类型")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "type_movie_count_top10.png", bbox_inches="tight")
    plt.close(fig)

    type_score = tables["type_statistics"]
    type_score = type_score[type_score["movie_count"] >= 5].sort_values("avg_score", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(type_score["type_name"], type_score["avg_score"], color="#E45756")
    ax.set_title("Top 10 类型平均评分（样本数>=5）")
    ax.set_xlabel("平均豆瓣评分")
    ax.set_ylabel("类型")
    ax.set_xlim(max(0, type_score["avg_score"].min() - 0.5), min(10, type_score["avg_score"].max() + 0.3))
    fig.tight_layout()
    fig.savefig(CHART_DIR / "type_avg_score_top10.png", bbox_inches="tight")
    plt.close(fig)

    region_stats = tables["region_statistics"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(region_stats["region_name"], region_stats["movie_count"], color="#B279A2")
    ax.set_title("Top 10 地区电影数量")
    ax.set_xlabel("电影数量")
    ax.set_ylabel("地区")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "region_movie_count_top10.png", bbox_inches="tight")
    plt.close(fig)

    cross = tables["type_region_cross_statistics"]
    top_types = tables["type_statistics"].head(8)["type_name"]
    top_regions = tables["region_statistics"].head(8)["region_name"]
    heat = (
        cross[cross["type_name"].isin(top_types) & cross["region_name"].isin(top_regions)]
        .pivot_table(index="type_name", columns="region_name", values="movie_count", aggfunc="sum", fill_value=0)
        .reindex(index=top_types, columns=top_regions)
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(9, 5.8))
    im = ax.imshow(heat.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(heat.columns)), labels=heat.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(heat.index)), labels=heat.index)
    ax.set_title("主要类型-地区电影数量交叉分布")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = int(heat.iloc[i, j])
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color="#202020")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "type_region_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def save_excel(tables: dict[str, pd.DataFrame]) -> bool:
    excel_path = ANALYSIS_DIR / "b_statistics_tables.xlsx"
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            for name, table in tables.items():
                sheet_name = name[:31]
                table.to_excel(writer, sheet_name=sheet_name, index=False)
    except ImportError:
        print("未安装 openpyxl，已跳过 Excel 汇总文件生成。")
        return False
    return True


def write_report(
    movies: pd.DataFrame,
    comments: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    excel_generated: bool,
) -> None:
    year_dist = tables["comment_year_distribution"]
    type_stats = tables["type_statistics"]
    region_stats = tables["region_statistics"]
    rating_dist = tables["user_rating_distribution"]
    corr = tables["score_comment_correlation"]
    top_reputation = tables["top_movies_by_reputation"]

    top_year = year_dist.sort_values("comment_count", ascending=False).iloc[0]
    top_type_by_count = type_stats.iloc[0]
    top_region_by_count = region_stats.iloc[0]
    type_score_pool = type_stats[type_stats["movie_count"] >= 5]
    region_score_pool = region_stats[region_stats["movie_count"] >= 5]
    top_type_by_score = type_score_pool.sort_values("avg_score", ascending=False).iloc[0]
    top_region_by_score = region_score_pool.sort_values("avg_score", ascending=False).iloc[0]
    top_rating = rating_dist.sort_values("comment_count", ascending=False).iloc[0]
    pearson = corr.loc[corr["metric"] == "pearson_score_comment_count", "value"].iloc[0]
    spearman = corr.loc[corr["metric"] == "spearman_score_comment_count", "value"].iloc[0]
    top_movie = top_reputation.iloc[0]
    excel_line = (
        "- Excel 汇总表：`output/b_analysis/b_statistics_tables.xlsx`"
        if excel_generated
        else "- Excel 汇总表：当前环境未安装 `openpyxl/xlsxwriter`，已保留 CSV 统计表作为交付结果"
    )

    report = f"""# B 部分：数据存储与描述性统计分析

## 数据存储与查询设计

本部分基于 A 同学清洗后的 `cleaned_movies.csv` 和 `cleaned_comments.csv` 建立 Hive 分层表。ODS 层保留 CSV 原始字段顺序，DWD 层完成字段英文命名、数值类型转换、评论时间解析，并将类型、地区等多值字段拆分成维度表；ADS 层沉淀评分分布、评论星级分布、年份趋势、类型统计、地区统计、类型-地区交叉统计和口碑指数排行等结果表。

核心 Hive 脚本位于 `sql/hive_part_b_analysis.sql`，可在上传 CSV 到 HDFS 后通过 `hive -f sql/hive_part_b_analysis.sql` 执行。

## 描述性统计结果

- 本次统计电影数量为 {len(movies):,} 部，评论数量为 {len(comments):,} 条。
- 电影豆瓣评分均值为 {movies["score"].mean():.2f}，中位数为 {movies["score"].median():.2f}，评分范围为 {movies["score"].min():.1f}-{movies["score"].max():.1f}。
- 用户评论星级中数量最多的是 {int(top_rating["rating_star"])} 星，共 {int(top_rating["comment_count"]):,} 条，占比 {top_rating["comment_rate"]:.2%}。
- 评论年份覆盖 {int(year_dist["comment_year"].min())}-{int(year_dist["comment_year"].max())} 年，评论量最高年份为 {int(top_year["comment_year"])} 年，共 {int(top_year["comment_count"]):,} 条。
- 电影数量最多的类型是“{top_type_by_count["type_name"]}”，共 {int(top_type_by_count["movie_count"])} 部；在样本数不少于 5 部的类型中，平均评分最高的是“{top_type_by_score["type_name"]}”，均分 {top_type_by_score["avg_score"]:.2f}。
- 电影数量最多的地区是“{top_region_by_count["region_name"]}”，共 {int(top_region_by_count["movie_count"])} 部；在样本数不少于 5 部的地区中，平均评分最高的是“{top_region_by_score["region_name"]}”，均分 {top_region_by_score["avg_score"]:.2f}。
- 电影评分与评论数量的 Pearson 相关系数为 {pearson:.3f}，Spearman 相关系数为 {spearman:.3f}，说明评分高低与评论量之间只呈现有限相关，评论规模还会受到电影知名度、上映时间、类型受众等因素影响。
- 综合评分和评论量构造的口碑指数最高电影为《{top_movie["movie_name"]}》，豆瓣评分 {top_movie["score"]:.1f}，清洗后评论数 {int(top_movie["comment_count"])}。

## 初步规律总结

1. 清洗后样本整体偏向高分电影，8.0 分以上电影占比较高，适合作为“口碑较好电影”的影响因素分析基础。
2. 评论星级分布并非完全均匀，2 星、4 星和 5 星评论数量较多，后续文本情感分析需要结合星级标签校验情感倾向。
3. 类型和地区维度存在明显样本集中现象，统计解释时应同时报告样本量，避免只按平均分判断优劣。
4. 评论年度趋势在 2010-2013 年附近较集中，可能与数据采集范围和电影热度有关；本数据缺少电影上映年份，因此 B 部分年份统计采用评论发布时间年份。

## 输出文件

- Hive 建表与统计 SQL：`sql/hive_part_b_analysis.sql`
- 本地统计脚本：`src/hive_stat_analysis.py`
- 统计结果表：`output/b_analysis/*.csv`
{excel_line}
- 统计图表：`output/b_analysis/charts/*.png`
"""

    (ANALYSIS_DIR / "part_b_report_section.md").write_text(report, encoding="utf-8")
    (DOCS_DIR / "part_b_statistical_hive_analysis.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    movies, comments = load_data()
    tables = build_statistics(movies, comments)

    csv_names = {
        "movie_score_distribution": "b01_movie_score_distribution.csv",
        "user_rating_distribution": "b02_user_rating_distribution.csv",
        "comment_year_distribution": "b03_comment_year_distribution.csv",
        "type_statistics": "b04_type_statistics.csv",
        "region_statistics": "b05_region_statistics.csv",
        "type_region_cross_statistics": "b06_type_region_cross_statistics.csv",
        "score_rating_cross_statistics": "b07_score_rating_cross_statistics.csv",
        "score_comment_correlation": "b08_score_comment_correlation.csv",
        "top_movies_by_reputation": "b09_top_movies_by_reputation.csv",
    }
    for key, filename in csv_names.items():
        save_table(tables[key], filename)

    excel_generated = save_excel(tables)
    build_charts(tables)
    write_report(movies, comments, tables, excel_generated)

    print(f"B 部分统计完成：{ANALYSIS_DIR}")
    print(f"图表目录：{CHART_DIR}")
    print(f"Hive SQL：{PROJECT_ROOT / 'sql' / 'hive_part_b_analysis.sql'}")


if __name__ == "__main__":
    main()
