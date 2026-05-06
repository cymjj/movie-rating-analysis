# -*- coding: utf-8 -*-
"""
D 部分：建模预测与可视化整合

基于 A/B/C 同学已经生成的清洗数据、统计结果和情感分析结果，完成：
1. 构造电影级建模数据集；
2. 建立评分回归模型和高口碑分类模型；
3. 评估模型效果；
4. 输出特征重要性、模型评估表、可视化图表和 ECharts 综合看板。

运行方式：
    python src/model_visualization.py
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ========== 路径配置 ==========
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
C_DIR = OUTPUT_DIR / "c_analysis"
D_DIR = OUTPUT_DIR / "d_analysis"
D_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

MOVIES_PATH = OUTPUT_DIR / "cleaned_movies.csv"
COMMENTS_PATH = OUTPUT_DIR / "cleaned_comments.csv"
SENTIMENT_PATH = C_DIR / "sentiment_results.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.25
HIGH_SCORE_THRESHOLD = 8.0


def setup_chinese_font() -> None:
    """设置 matplotlib 中文显示。"""
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def read_csv_safely(path: Path) -> pd.DataFrame:
    """兼容不同编码读取 CSV。"""
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def split_first_value(value: object, sep: str = "|") -> str:
    """从类型/地区/主演等多值字段中取第一个值。"""
    if pd.isna(value):
        return "未知"
    text = str(value).strip()
    if not text:
        return "未知"
    # 兼容不同分隔符
    for s in ["|", "/", "、", ",", "，"]:
        text = text.replace(s, sep)
    parts = [p.strip() for p in text.split(sep) if p.strip()]
    return parts[0] if parts else "未知"


def simplify_rare_categories(series: pd.Series, min_count: int = 3, other_name: str = "其他") -> pd.Series:
    """将低频类别合并为“其他”，降低模型过拟合风险。"""
    counts = series.fillna("未知").astype(str).value_counts()
    keep = set(counts[counts >= min_count].index)
    return series.fillna("未知").astype(str).apply(lambda x: x if x in keep else other_name)


def build_model_dataset() -> pd.DataFrame:
    """整合 A/C 输出，构造电影级特征表。"""
    movies = read_csv_safely(MOVIES_PATH)
    comments = read_csv_safely(COMMENTS_PATH)

    # 统一主键与评分字段
    movies["movieid"] = pd.to_numeric(movies["ID"], errors="coerce")
    movies["douban_score"] = pd.to_numeric(movies["评分"], errors="coerce")
    movies["comment_count"] = pd.to_numeric(movies.get("comment_count", 0), errors="coerce").fillna(0)

    comments["movieid"] = pd.to_numeric(comments["MOVIEID"], errors="coerce")
    comments["user_rating"] = pd.to_numeric(comments.get("RATING"), errors="coerce")
    comments["text_len"] = comments.get("cleaned_text", comments.get("CONTENT", "")).astype(str).str.len()

    comment_agg = (
        comments.dropna(subset=["movieid"])
        .groupby("movieid")
        .agg(
            avg_user_rating=("user_rating", "mean"),
            std_user_rating=("user_rating", "std"),
            avg_text_len=("text_len", "mean"),
            user_rating_count=("user_rating", "count"),
        )
        .reset_index()
    )

    # C 同学情感分析结果：逐条评论情感分数
    if SENTIMENT_PATH.exists():
        sentiment = read_csv_safely(SENTIMENT_PATH)
        sentiment["movieid"] = pd.to_numeric(sentiment["movieid"], errors="coerce")
        sentiment["sentiment"] = pd.to_numeric(sentiment["sentiment"], errors="coerce")
        sentiment["score"] = pd.to_numeric(sentiment.get("score"), errors="coerce")
        sentiment = sentiment.dropna(subset=["movieid", "sentiment"])
        sentiment["is_positive_sentiment"] = (sentiment["sentiment"] >= 0.60).astype(int)
        sentiment["is_negative_sentiment"] = (sentiment["sentiment"] <= 0.40).astype(int)
        sentiment["is_high_user_score"] = (sentiment["score"] >= 4).astype(int)
        sentiment["is_low_user_score"] = (sentiment["score"] <= 2).astype(int)
        sentiment_agg = (
            sentiment.groupby("movieid")
            .agg(
                avg_sentiment=("sentiment", "mean"),
                std_sentiment=("sentiment", "std"),
                positive_sentiment_ratio=("is_positive_sentiment", "mean"),
                negative_sentiment_ratio=("is_negative_sentiment", "mean"),
                high_user_score_ratio=("is_high_user_score", "mean"),
                low_user_score_ratio=("is_low_user_score", "mean"),
                sentiment_comment_count=("sentiment", "count"),
            )
            .reset_index()
        )
    else:
        sentiment_agg = pd.DataFrame({"movieid": []})

    # 类别特征工程
    movies["type_primary"] = movies["类型"].apply(split_first_value)
    movies["region_primary"] = movies["地区"].apply(split_first_value)
    movies["actor_primary"] = movies["主演"].apply(split_first_value)
    movies["director_primary"] = movies["导演"].apply(split_first_value)
    movies["feature_tag"] = movies["特色"].fillna("未知").astype(str).replace("", "未知")
    movies["type_count"] = movies["类型"].fillna("").astype(str).apply(lambda x: max(1, len([p for p in x.replace("/", "|").split("|") if p.strip()])))
    movies["actor_count"] = movies["主演"].fillna("").astype(str).apply(lambda x: max(1, len([p for p in x.replace("/", "|").split("|") if p.strip()])))

    # 高频类别保留，低频合并，避免 610 条样本下类别过多
    movies["director_group"] = simplify_rare_categories(movies["director_primary"], min_count=3, other_name="其他导演")
    movies["actor_group"] = simplify_rare_categories(movies["actor_primary"], min_count=3, other_name="其他演员")

    dataset = movies.merge(comment_agg, on="movieid", how="left")
    if not sentiment_agg.empty:
        dataset = dataset.merge(sentiment_agg, on="movieid", how="left")

    # 缺失值填充
    numeric_fill_cols = [
        "avg_user_rating",
        "std_user_rating",
        "avg_text_len",
        "user_rating_count",
        "avg_sentiment",
        "std_sentiment",
        "positive_sentiment_ratio",
        "negative_sentiment_ratio",
        "high_user_score_ratio",
        "low_user_score_ratio",
        "sentiment_comment_count",
    ]
    for col in numeric_fill_cols:
        if col not in dataset.columns:
            dataset[col] = 0
        dataset[col] = pd.to_numeric(dataset[col], errors="coerce")
        if col.startswith("avg_sentiment") or col.startswith("positive"):
            dataset[col] = dataset[col].fillna(dataset[col].median() if dataset[col].notna().any() else 0.5)
        else:
            dataset[col] = dataset[col].fillna(0)

    dataset["high_reputation"] = (dataset["douban_score"] >= HIGH_SCORE_THRESHOLD).astype(int)
    dataset = dataset.dropna(subset=["movieid", "douban_score"]).copy()

    selected_cols = [
        "movieid",
        "电影名",
        "douban_score",
        "high_reputation",
        "comment_count",
        "avg_user_rating",
        "std_user_rating",
        "avg_text_len",
        "avg_sentiment",
        "std_sentiment",
        "positive_sentiment_ratio",
        "negative_sentiment_ratio",
        "high_user_score_ratio",
        "low_user_score_ratio",
        "type_count",
        "actor_count",
        "type_primary",
        "region_primary",
        "feature_tag",
        "director_group",
        "actor_group",
    ]
    dataset = dataset[selected_cols]
    dataset.to_csv(D_DIR / "model_dataset.csv", index=False, encoding="utf-8-sig")
    return dataset


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """构建数值+类别统一预处理器。"""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer, numeric_features: list[str], categorical_features: list[str]) -> list[str]:
    """取得预处理后的特征名。"""
    names: list[str] = list(numeric_features)
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    names.extend(cat_names)
    return names


def regression_modeling(dataset: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """回归任务：预测豆瓣电影评分。"""
    X = dataset[numeric_features + categorical_features]
    y = dataset["douban_score"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, dataset.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    models = {
        "Ridge回归": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "随机森林回归": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    predictions = []
    trained_pipelines = {}
    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocess", make_preprocessor(numeric_features, categorical_features)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "task": "评分回归",
                "model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": math.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred),
            }
        )
        tmp = dataset.loc[idx_test, ["movieid", "电影名", "douban_score"]].copy()
        tmp["model"] = name
        tmp["pred_score"] = pred
        tmp["abs_error"] = (tmp["douban_score"] - tmp["pred_score"]).abs()
        predictions.append(tmp)
        trained_pipelines[name] = pipe

    metrics = pd.DataFrame(rows).sort_values("RMSE")
    pred_df = pd.concat(predictions, ignore_index=True)
    metrics.to_csv(D_DIR / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(D_DIR / "regression_predictions.csv", index=False, encoding="utf-8-sig")

    # 随机森林特征重要性
    rf_pipe = trained_pipelines["随机森林回归"]
    feature_names = get_feature_names(rf_pipe.named_steps["preprocess"], numeric_features, categorical_features)
    importances = rf_pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    fi.to_csv(D_DIR / "regression_feature_importance.csv", index=False, encoding="utf-8-sig")

    return metrics, pred_df, fi


def classification_modeling(dataset: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """分类任务：预测电影是否属于高口碑电影。"""
    X = dataset[numeric_features + categorical_features]
    y = dataset["high_reputation"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, dataset.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "逻辑回归": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "随机森林分类": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    predictions = []
    trained_pipelines = {}
    cm_best = None
    best_f1 = -1

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocess", make_preprocessor(numeric_features, categorical_features)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            proba = pipe.predict_proba(X_test)[:, 1]
        else:
            proba = pred
        auc_value = roc_auc_score(y_test, proba) if len(set(y_test)) > 1 else np.nan
        f1 = f1_score(y_test, pred, zero_division=0)
        rows.append(
            {
                "task": "高口碑分类",
                "model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1": f1,
                "AUC": auc_value,
            }
        )
        tmp = dataset.loc[idx_test, ["movieid", "电影名", "douban_score", "high_reputation"]].copy()
        tmp["model"] = name
        tmp["pred_high_reputation"] = pred
        tmp["pred_probability"] = proba
        predictions.append(tmp)
        trained_pipelines[name] = pipe
        if f1 > best_f1:
            best_f1 = f1
            cm_best = confusion_matrix(y_test, pred)

    metrics = pd.DataFrame(rows).sort_values("F1", ascending=False)
    pred_df = pd.concat(predictions, ignore_index=True)
    metrics.to_csv(D_DIR / "classification_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(D_DIR / "classification_predictions.csv", index=False, encoding="utf-8-sig")

    rf_pipe = trained_pipelines["随机森林分类"]
    feature_names = get_feature_names(rf_pipe.named_steps["preprocess"], numeric_features, categorical_features)
    importances = rf_pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    fi.to_csv(D_DIR / "classification_feature_importance.csv", index=False, encoding="utf-8-sig")

    if cm_best is None:
        cm_best = np.zeros((2, 2), dtype=int)
    pd.DataFrame(cm_best, index=["真实非高口碑", "真实高口碑"], columns=["预测非高口碑", "预测高口碑"]).to_csv(
        D_DIR / "classification_confusion_matrix.csv", encoding="utf-8-sig"
    )
    return metrics, pred_df, fi, cm_best


def save_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, xlabel: str, ylabel: str, path: Path, topn: int = 15) -> None:
    plot_df = df.head(topn).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(plot_df[x_col].astype(str), plot_df[y_col])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_visualizations(
    dataset: pd.DataFrame,
    reg_metrics: pd.DataFrame,
    reg_pred: pd.DataFrame,
    reg_fi: pd.DataFrame,
    clf_metrics: pd.DataFrame,
    clf_fi: pd.DataFrame,
    cm: np.ndarray,
) -> None:
    """输出 D 部分全部图表。"""
    setup_chinese_font()

    # 1. 模型流程图
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axis("off")
    steps = ["A 数据清洗\n电影表+评论表", "B 统计分析\n评分/类型/地区", "C 文本情感\n词频+情感得分", "D 特征融合\n电影级样本", "模型训练\n回归+分类", "评估与可视化\n结论输出"]
    x_positions = np.linspace(0.08, 0.92, len(steps))
    for i, (x, text) in enumerate(zip(x_positions, steps)):
        ax.text(
            x,
            0.55,
            text,
            ha="center",
            va="center",
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1.2),
        )
        if i < len(steps) - 1:
            ax.annotate("", xy=(x_positions[i + 1] - 0.055, 0.55), xytext=(x + 0.055, 0.55), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("D 部分建模预测与可视化流程", fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(D_DIR / "model_pipeline_flow.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. 回归模型效果对比
    fig, ax = plt.subplots(figsize=(8, 5))
    order = reg_metrics.sort_values("RMSE")
    ax.bar(order["model"], order["RMSE"])
    ax.set_title("评分回归模型 RMSE 对比")
    ax.set_xlabel("模型")
    ax.set_ylabel("RMSE（越低越好）")
    for i, v in enumerate(order["RMSE"]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(D_DIR / "regression_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. 最优回归模型预测散点图
    best_reg_model = reg_metrics.iloc[0]["model"]
    best_reg_pred = reg_pred[reg_pred["model"] == best_reg_model].copy()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(best_reg_pred["douban_score"], best_reg_pred["pred_score"], alpha=0.75)
    min_v = min(best_reg_pred["douban_score"].min(), best_reg_pred["pred_score"].min())
    max_v = max(best_reg_pred["douban_score"].max(), best_reg_pred["pred_score"].max())
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    ax.set_title(f"{best_reg_model}：真实评分 vs 预测评分")
    ax.set_xlabel("真实豆瓣评分")
    ax.set_ylabel("预测豆瓣评分")
    plt.tight_layout()
    plt.savefig(D_DIR / "regression_actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. 回归残差图
    best_reg_pred["residual"] = best_reg_pred["douban_score"] - best_reg_pred["pred_score"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(best_reg_pred["pred_score"], best_reg_pred["residual"], alpha=0.75)
    ax.axhline(0, linestyle="--")
    ax.set_title(f"{best_reg_model}：残差分布")
    ax.set_xlabel("预测评分")
    ax.set_ylabel("残差（真实-预测）")
    plt.tight_layout()
    plt.savefig(D_DIR / "regression_residuals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. 分类模型效果对比
    fig, ax = plt.subplots(figsize=(8, 5))
    order = clf_metrics.sort_values("F1", ascending=False)
    ax.bar(order["model"], order["F1"])
    ax.set_title("高口碑分类模型 F1 对比")
    ax.set_xlabel("模型")
    ax.set_ylabel("F1（越高越好）")
    for i, v in enumerate(order["F1"]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(D_DIR / "classification_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 6. 混淆矩阵
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    im = ax.imshow(cm)
    ax.set_xticks([0, 1], labels=["预测非高口碑", "预测高口碑"])
    ax.set_yticks([0, 1], labels=["真实非高口碑", "真实高口碑"])
    ax.set_title("最优分类模型混淆矩阵")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(D_DIR / "classification_confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 7. 特征重要性
    save_bar_chart(reg_fi, "feature", "importance", "评分回归特征重要性 TOP15", "重要性", "特征", D_DIR / "regression_feature_importance.png")
    save_bar_chart(clf_fi, "feature", "importance", "高口碑分类特征重要性 TOP15", "重要性", "特征", D_DIR / "classification_feature_importance.png")

    # 8. 综合数据关系图：情感、用户评分与豆瓣评分
    fig, ax = plt.subplots(figsize=(8, 5.8))
    sc = ax.scatter(dataset["avg_sentiment"], dataset["douban_score"], s=np.clip(dataset["comment_count"], 10, 220), alpha=0.45)
    ax.set_title("电影平均情感分数与豆瓣评分关系（点大小代表评论数）")
    ax.set_xlabel("平均情感分数")
    ax.set_ylabel("豆瓣评分")
    plt.tight_layout()
    plt.savefig(D_DIR / "sentiment_score_bubble.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_echarts_dashboard(dataset: pd.DataFrame, reg_metrics: pd.DataFrame, clf_metrics: pd.DataFrame, reg_fi: pd.DataFrame, clf_fi: pd.DataFrame) -> None:
    """生成一个可以直接打开的 ECharts 综合可视化页面。"""
    top_movies = dataset.sort_values("douban_score", ascending=False).head(10)
    type_score = dataset.groupby("type_primary", as_index=False)["douban_score"].mean().sort_values("douban_score", ascending=False).head(10)
    region_count = dataset["region_primary"].value_counts().head(10).reset_index()
    region_count.columns = ["region", "count"]
    scatter_df = dataset[["avg_sentiment", "douban_score", "comment_count", "电影名"]].dropna().copy()
    scatter_df = scatter_df.sample(min(300, len(scatter_df)), random_state=RANDOM_STATE)

    payload = {
        "top_movie_names": top_movies["电影名"].astype(str).tolist(),
        "top_movie_scores": top_movies["douban_score"].round(2).tolist(),
        "type_names": type_score["type_primary"].astype(str).tolist(),
        "type_scores": type_score["douban_score"].round(2).tolist(),
        "region_names": region_count["region"].astype(str).tolist(),
        "region_counts": region_count["count"].astype(int).tolist(),
        "scatter": scatter_df.apply(lambda r: [round(float(r["avg_sentiment"]), 4), round(float(r["douban_score"]), 2), int(r["comment_count"]), str(r["电影名"])], axis=1).tolist(),
        "reg_models": reg_metrics["model"].tolist(),
        "reg_rmse": reg_metrics["RMSE"].round(4).tolist(),
        "clf_models": clf_metrics["model"].tolist(),
        "clf_f1": clf_metrics["F1"].round(4).tolist(),
        "reg_fi_names": reg_fi.head(10)["feature"].astype(str).tolist()[::-1],
        "reg_fi_values": reg_fi.head(10)["importance"].round(4).tolist()[::-1],
        "clf_fi_names": clf_fi.head(10)["feature"].astype(str).tolist()[::-1],
        "clf_fi_values": clf_fi.head(10)["importance"].round(4).tolist()[::-1],
    }

    html = f"""<!DOCTYPE html>
<html lang=\"zh-CN\">
<head>
<meta charset=\"UTF-8\" />
<title>豆瓣电影评分与口碑影响因素分析 - D 部分可视化看板</title>
<script src=\"https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js\"></script>
<style>
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Microsoft YaHei', Arial, sans-serif; background: #f5f7fb; color: #222; }}
header {{ background: #0b5cad; color: white; padding: 22px 36px; }}
header h1 {{ margin: 0; font-size: 28px; }}
header p {{ margin: 8px 0 0; opacity: 0.9; }}
.grid {{ display: grid; grid-template-columns: repeat(2, minmax(420px, 1fr)); gap: 18px; padding: 20px; }}
.card {{ background: white; border-radius: 14px; box-shadow: 0 4px 14px rgba(0,0,0,0.08); padding: 14px; }}
.chart {{ height: 380px; }}
.full {{ grid-column: 1 / -1; }}
.note {{ padding: 0 24px 24px; line-height: 1.8; }}
</style>
</head>
<body>
<header>
  <h1>豆瓣电影评分与口碑影响因素分析：建模预测与可视化看板</h1>
  <p>数据来源：A 清洗数据 + B 统计分析 + C 文本情感分析；本页为 D 部分整合展示。</p>
</header>
<div class=\"grid\">
  <div class=\"card\"><div id=\"topMovies\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"typeScore\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"regionCount\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"scatter\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"regModel\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"clfModel\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"regFi\" class=\"chart\"></div></div>
  <div class=\"card\"><div id=\"clfFi\" class=\"chart\"></div></div>
</div>
<div class=\"note\">
  <b>说明：</b>回归模型用于预测电影豆瓣评分，分类模型用于判断电影是否为高口碑电影（评分 ≥ {HIGH_SCORE_THRESHOLD}）。特征包括类型、地区、特色、导演/主演分组、评论数量、用户评分、文本长度、情感均值以及正负向情感比例等。
</div>
<script>
const data = {json.dumps(payload, ensure_ascii=False)};
function chart(id, option) {{ const c = echarts.init(document.getElementById(id)); c.setOption(option); window.addEventListener('resize', () => c.resize()); }}
chart('topMovies', {{ title: {{text: 'TOP10 高评分电影'}}, tooltip: {{}}, xAxis: {{type:'value'}}, yAxis: {{type:'category', data:data.top_movie_names.reverse()}}, series:[{{type:'bar', data:data.top_movie_scores.reverse()}}] }});
chart('typeScore', {{ title: {{text: '类型平均评分 TOP10'}}, tooltip: {{}}, xAxis: {{type:'category', data:data.type_names, axisLabel:{{rotate:35}}}}, yAxis: {{type:'value', min:6}}, series:[{{type:'bar', data:data.type_scores}}] }});
chart('regionCount', {{ title: {{text: '地区电影数量 TOP10'}}, tooltip: {{}}, xAxis: {{type:'category', data:data.region_names, axisLabel:{{rotate:35}}}}, yAxis: {{type:'value'}}, series:[{{type:'bar', data:data.region_counts}}] }});
chart('scatter', {{ title: {{text: '情感分数与豆瓣评分'}}, tooltip: {{ formatter: p => `${{p.data[3]}}<br/>情感:${{p.data[0]}}<br/>评分:${{p.data[1]}}<br/>评论数:${{p.data[2]}}` }}, xAxis: {{name:'平均情感'}}, yAxis: {{name:'豆瓣评分'}}, series:[{{type:'scatter', data:data.scatter, symbolSize: v => Math.max(5, Math.min(28, Math.sqrt(v[2])))}}] }});
chart('regModel', {{ title: {{text: '回归模型 RMSE 对比'}}, tooltip: {{}}, xAxis: {{type:'category', data:data.reg_models}}, yAxis: {{type:'value'}}, series:[{{type:'bar', data:data.reg_rmse}}] }});
chart('clfModel', {{ title: {{text: '分类模型 F1 对比'}}, tooltip: {{}}, xAxis: {{type:'category', data:data.clf_models}}, yAxis: {{type:'value', max:1}}, series:[{{type:'bar', data:data.clf_f1}}] }});
chart('regFi', {{ title: {{text: '评分回归特征重要性'}}, tooltip: {{}}, xAxis: {{type:'value'}}, yAxis: {{type:'category', data:data.reg_fi_names}}, series:[{{type:'bar', data:data.reg_fi_values}}] }});
chart('clfFi', {{ title: {{text: '高口碑分类特征重要性'}}, tooltip: {{}}, xAxis: {{type:'value'}}, yAxis: {{type:'category', data:data.clf_fi_names}}, series:[{{type:'bar', data:data.clf_fi_values}}] }});
</script>
</body>
</html>
"""
    (D_DIR / "echarts_dashboard.html").write_text(html, encoding="utf-8")


def generate_report_section(dataset: pd.DataFrame, reg_metrics: pd.DataFrame, clf_metrics: pd.DataFrame, reg_fi: pd.DataFrame, clf_fi: pd.DataFrame) -> None:
    """生成可直接放入大报告/PPT 的 D 部分文字。"""
    best_reg = reg_metrics.iloc[0]
    best_clf = clf_metrics.iloc[0]
    top_reg_features = "、".join(reg_fi.head(5)["feature"].astype(str).tolist())
    top_clf_features = "、".join(clf_fi.head(5)["feature"].astype(str).tolist())
    high_count = int(dataset["high_reputation"].sum())
    low_count = int(len(dataset) - high_count)

    report = f"""# D 部分：建模预测与可视化整合

## 1. 本部分任务定位

D 同学负责在 A、B、C 三位同学已有结果基础上完成建模预测与最终可视化整合。A 部分提供清洗后的电影表与评论表，B 部分提供评分、类型、地区等统计结果，C 部分提供评论文本的高频词和情感分数。本部分进一步将这些结果融合为电影级建模数据集，构建评分预测模型和高口碑分类模型，并输出可用于汇报展示的模型评估图、特征重要性图和综合可视化看板。

## 2. 建模数据集构造

本部分以电影为分析粒度，将 `cleaned_movies.csv`、`cleaned_comments.csv` 和 `output/c_analysis/sentiment_results.csv` 进行关联，最终得到 `output/d_analysis/model_dataset.csv`。样本量为 **{len(dataset)} 部电影**，其中高口碑电影（豆瓣评分 ≥ {HIGH_SCORE_THRESHOLD}）为 **{high_count} 部**，非高口碑电影为 **{low_count} 部**。

特征主要包括四类：第一类是电影基础属性，例如主类型、主地区、特色标签、导演分组、主演分组；第二类是热度特征，例如评论数量；第三类是用户评价特征，例如评论星级均值、评论星级标准差；第四类是文本口碑特征，例如平均情感分数、情感标准差、正向情感比例、负向情感比例、高分评论比例和低分评论比例。

## 3. 模型设计

本部分设计了两个建模任务。

第一，评分回归任务。该任务以电影豆瓣评分为目标变量，使用 Ridge 回归和随机森林回归进行对比。Ridge 回归用于提供线性基准，随机森林回归用于捕捉类型、地区、情感、评论数量之间可能存在的非线性关系。

第二，高口碑分类任务。该任务将豆瓣评分 ≥ {HIGH_SCORE_THRESHOLD} 的电影标记为高口碑电影，将其余电影标记为非高口碑电影，使用逻辑回归和随机森林分类模型进行对比。逻辑回归作为可解释性较强的线性分类模型，随机森林分类模型用于分析非线性特征组合对高口碑判断的影响。

建模时对数值型特征进行缺失值填充和标准化，对类别型特征进行缺失值填充和 One-Hot 编码。数据集按照 75% 训练集、25% 测试集划分，并固定随机种子，保证结果可以复现。

## 4. 模型评估结果

评分回归任务中，当前测试集表现最好的模型是 **{best_reg['model']}**，MAE 为 **{best_reg['MAE']:.3f}**，RMSE 为 **{best_reg['RMSE']:.3f}**，R² 为 **{best_reg['R2']:.3f}**。这说明模型能够利用评论评分、情感倾向、类型地区等特征对电影评分进行一定程度的预测，但电影评分还会受到导演声誉、时代背景、观影群体偏好等复杂因素影响，因此预测误差仍然存在。

高口碑分类任务中，当前测试集表现最好的模型是 **{best_clf['model']}**，Accuracy 为 **{best_clf['Accuracy']:.3f}**，Precision 为 **{best_clf['Precision']:.3f}**，Recall 为 **{best_clf['Recall']:.3f}**，F1 为 **{best_clf['F1']:.3f}**，AUC 为 **{best_clf['AUC']:.3f}**。该结果表明，融合评分、评论和文本情感特征后，模型能够较好地区分高口碑电影与普通电影。

## 5. 特征重要性分析

评分回归模型中，重要性较高的特征主要包括：**{top_reg_features}**。这说明电影评分不仅与评论中的用户打分直接相关，也与情感倾向、评论热度和电影基本属性有关。

高口碑分类模型中，重要性较高的特征主要包括：**{top_clf_features}**。从结果看，高口碑电影往往具有更高的用户评分均值、更高的正向情感比例，以及更稳定的口碑表现；同时，类型、地区、导演等属性也会对口碑判断产生一定影响。

## 6. 可视化成果

本部分输出的主要图表包括：

- `model_pipeline_flow.png`：建模流程图，展示 A/B/C/D 各部分如何衔接；
- `regression_model_comparison.png`：评分回归模型效果对比；
- `regression_actual_vs_predicted.png`：真实评分与预测评分关系图；
- `regression_residuals.png`：回归残差分析图；
- `classification_model_comparison.png`：高口碑分类模型效果对比；
- `classification_confusion_matrix.png`：分类混淆矩阵；
- `regression_feature_importance.png`：评分预测特征重要性；
- `classification_feature_importance.png`：高口碑分类特征重要性；
- `sentiment_score_bubble.png`：平均情感分数、豆瓣评分和评论数量关系图；
- `echarts_dashboard.html`：最终综合可视化看板，可直接用浏览器打开展示。

## 7. 结论

通过本部分建模可以看出，电影/电视剧评分与口碑受到多因素共同影响。用户评论星级和文本情感是最直接的口碑信号，评论数量反映作品热度，类型、地区、导演和主演等属性则体现作品的内容特征与受众基础。单一指标无法完整解释口碑表现，将结构化评分数据与非结构化评论文本结合后，可以更全面地分析影视作品评分与口碑形成机制。

本研究的不足在于样本规模相对有限，且情感分析主要基于现有中文情感工具或词典，可能无法完全识别反讽、隐喻和复杂语境。后续可以进一步引入更大规模数据、更多时间特征，以及 BERT 等深度学习文本模型，提高口碑预测的准确性和解释能力。
"""
    (DOCS_DIR / "part_d_model_visualization.md").write_text(report, encoding="utf-8")
    (D_DIR / "part_d_report_section.md").write_text(report, encoding="utf-8")


def update_readme() -> None:
    """在 README 末尾追加 D 部分说明，若已存在则不重复追加。"""
    readme_path = PROJECT_ROOT / "README.md"
    old = readme_path.read_text(encoding="utf-8", errors="ignore") if readme_path.exists() else ""
    marker = "## D 部分：建模预测与可视化整合"
    if marker in old:
        return
    addition = f"""

## D 部分：建模预测与可视化整合

本项目已补充 D 同学负责的建模预测与可视化整合模块，基于 A 部分清洗数据、B 部分统计分析结果和 C 部分情感分析结果，构造电影级特征表，完成评分回归、高口碑分类、特征重要性分析和最终可视化看板。

### 新增文件

- `src/model_visualization.py`：D 部分主程序，完成特征融合、模型训练、模型评估和图表生成。
- `docs/part_d_model_visualization.md`：可直接写入报告的 D 部分章节。
- `output/d_analysis/model_dataset.csv`：电影级建模数据集。
- `output/d_analysis/regression_metrics.csv`：评分回归模型评估表。
- `output/d_analysis/classification_metrics.csv`：高口碑分类模型评估表。
- `output/d_analysis/regression_feature_importance.csv`：评分预测特征重要性。
- `output/d_analysis/classification_feature_importance.csv`：高口碑分类特征重要性。
- `output/d_analysis/*.png`：模型流程图、模型对比图、混淆矩阵、特征重要性图等。
- `output/d_analysis/echarts_dashboard.html`：最终综合可视化看板，双击或用浏览器打开即可展示。

### 运行方式

```powershell
python -m pip install pandas numpy scikit-learn matplotlib
python -u src\\model_visualization.py
```

### D 部分任务完成情况

- 构建分类/回归模型：已完成。
- 训练和评估模型：已完成，评估结果保存在 `output/d_analysis/`。
- 做特征重要性分析：已完成，输出 CSV 和 PNG 图表。
- 用 ECharts 制作最终可视化：已完成，输出 `echarts_dashboard.html`。
- 整合结论：已完成，见 `docs/part_d_model_visualization.md`。
"""
    readme_path.write_text(old.rstrip() + addition, encoding="utf-8")


def main() -> None:
    setup_chinese_font()
    print("[1/7] 构造 D 部分建模数据集...")
    dataset = build_model_dataset()

    numeric_features = [
        "comment_count",
        "avg_user_rating",
        "std_user_rating",
        "avg_text_len",
        "avg_sentiment",
        "std_sentiment",
        "positive_sentiment_ratio",
        "negative_sentiment_ratio",
        "high_user_score_ratio",
        "low_user_score_ratio",
        "type_count",
        "actor_count",
    ]
    categorical_features = ["type_primary", "region_primary", "feature_tag", "director_group", "actor_group"]

    print("[2/7] 训练评分回归模型...")
    reg_metrics, reg_pred, reg_fi = regression_modeling(dataset, numeric_features, categorical_features)

    print("[3/7] 训练高口碑分类模型...")
    clf_metrics, clf_pred, clf_fi, cm = classification_modeling(dataset, numeric_features, categorical_features)

    print("[4/7] 生成模型图表...")
    make_visualizations(dataset, reg_metrics, reg_pred, reg_fi, clf_metrics, clf_fi, cm)

    print("[5/7] 生成 ECharts 综合看板...")
    make_echarts_dashboard(dataset, reg_metrics, clf_metrics, reg_fi, clf_fi)

    print("[6/7] 生成 D 部分报告文字...")
    generate_report_section(dataset, reg_metrics, clf_metrics, reg_fi, clf_fi)

    print("[7/7] 更新 README...")
    update_readme()

    print("\nD 部分全部完成，输出目录：", D_DIR)
    print("\n评分回归评估：")
    print(reg_metrics.to_string(index=False))
    print("\n高口碑分类评估：")
    print(clf_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
