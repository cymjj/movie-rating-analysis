# -*- coding: utf-8 -*-
"""
豆瓣电影数据清洗脚本
"""

import pandas as pd
import sqlite3
import re
from pathlib import Path
import matplotlib.pyplot as plt

# ========== 配置 ==========
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_MOVIE_PATH = DATA_DIR / 'movie_10.csv'
DB_PATH = DATA_DIR / 'douban.db'
MAX_MOVIES = 800          # 保留电影数上限
MAX_COMMENTS = 80000      # 评论抽样上限

# ========== 辅助函数 ==========
def normalize_title(s):
    if pd.isna(s):
        return s
    s = str(s).strip()
    s = re.sub(r'[（(]', '(', s)
    s = re.sub(r'[）)]', ')', s)
    s = re.sub(r'[、，,]', ',', s)
    return s

def clean_text(text):
    if pd.isna(text):
        return ''
    text = str(text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'[\n\r\t]', ' ', text)
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：“”‘’【】《》\s\.!?]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ========== 1. 读取数据 ==========
print("正在加载数据...")
movies_raw = pd.read_csv(CSV_MOVIE_PATH, encoding='utf-8-sig')
conn = sqlite3.connect(DB_PATH)

movie_tiny = pd.read_sql_query("SELECT ID, NAME FROM movie", conn)
movie_chinese = pd.read_sql_query("SELECT ID, NAME FROM movie_chinese", conn)
conn.close()

movie_tiny['ID'] = movie_tiny['ID'].astype(int)
movie_chinese['ID'] = movie_chinese['ID'].astype(int)
movie_db = pd.concat([movie_tiny, movie_chinese], ignore_index=True).drop_duplicates(subset=['NAME'], keep='first')

conn = sqlite3.connect(DB_PATH)
comments_raw = pd.read_sql_query("SELECT * FROM comment", conn)
conn.close()

# ========== 2. 匹配电影ID ==========
movies_raw['电影名_norm'] = movies_raw['电影名'].apply(normalize_title)
movie_db['NAME_norm'] = movie_db['NAME'].apply(normalize_title)
movies_raw = movies_raw.merge(movie_db[['ID', 'NAME_norm']], left_on='电影名_norm', right_on='NAME_norm', how='left')
movies_raw = movies_raw.dropna(subset=['ID'])
movies_raw['ID'] = movies_raw['ID'].astype(int)
movies_raw = movies_raw.drop(columns=['电影名_norm', 'NAME_norm'])

# ========== 3. 筛选有评论的电影 ==========
comments_raw['MOVIEID'] = pd.to_numeric(comments_raw['MOVIEID'], errors='coerce')
comments_raw = comments_raw.dropna(subset=['MOVIEID'])
comments_raw['MOVIEID'] = comments_raw['MOVIEID'].astype(int)
commented_ids = comments_raw['MOVIEID'].unique()

movies = movies_raw[movies_raw['ID'].isin(commented_ids)].copy()
movies = movies.sort_values('评分', ascending=False).drop_duplicates(subset=['ID'], keep='first')
if '评分' in movies.columns:
    movies = movies[~((movies['评分'] > 10) | (movies['评分'] < 2))]
if MAX_MOVIES is not None and len(movies) > MAX_MOVIES:
    movies = movies.sort_values('评分', ascending=False).head(MAX_MOVIES)

# ========== 4. 电影表清洗 ==========
movies['导演'] = movies['导演'].fillna('未知')
movies['主演'] = movies['主演'].fillna('未知')
movies['类型'] = movies['类型'].fillna('其他')
movies['地区'] = movies['地区'].fillna('未知')
movies['类型'] = movies['类型'].astype(str).str.replace('/', '|').str.replace('、', '|').str.replace(',', '|')

# ========== 5. 评论表筛选与清洗 ==========
valid_ids = movies['ID'].unique().tolist()
comments = comments_raw[comments_raw['MOVIEID'].isin(valid_ids)].copy()
if len(comments) > MAX_COMMENTS:
    comments = comments.sample(n=MAX_COMMENTS, random_state=42)

if 'ID' in comments.columns:
    comments = comments.drop_duplicates(subset=['ID'], keep='first')
comments = comments.dropna(subset=['CONTENT'])
if 'RATING' in comments.columns:
    comments = comments[(comments['RATING'] >= 1) & (comments['RATING'] <= 5)]
comments = comments[comments['CONTENT'].astype(str).str.len() >= 2]

# 文本清洗
comments['cleaned_text'] = comments['CONTENT'].apply(clean_text)
comments = comments[comments['cleaned_text'].str.len() >= 2]

# 关联验证与评论数统计
comments = comments[comments['MOVIEID'].isin(movies['ID'])]
comment_stats = comments.groupby('MOVIEID').size().reset_index(name='comment_count')
movies = movies.merge(comment_stats, left_on='ID', right_on='MOVIEID', how='left')
movies['comment_count'] = movies['comment_count'].fillna(0).astype(int)

print(f"最终电影数量: {len(movies)}")
print(f"最终评论数量: {len(comments)}")

# ========== 6. 可视化 ==========
if len(movies) > 0 and len(comments) > 0:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    rating = movies['评分'].dropna()
    if len(rating) > 0:
        ax1.hist(rating, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.set_title(f'清洗后电影评分分布 (n={len(movies)})')
    ax1.set_xlabel('豆瓣评分')
    ax1.set_ylabel('电影数量')
    
    cc = comments.groupby('MOVIEID').size()
    ax2.hist(cc, bins=30, edgecolor='black', alpha=0.7, color='coral')
    ax2.set_title('每部电影的评论数量分布')
    ax2.set_xlabel('评论数')
    ax2.set_ylabel('电影数量')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'rating_comment_distribution.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"已保存图表：{OUTPUT_DIR / 'rating_comment_distribution.png'}")

# ========== 7. 保存结果 ==========
movies.to_csv(OUTPUT_DIR / 'cleaned_movies.csv', index=False, encoding='utf-8-sig')
comments.to_csv(OUTPUT_DIR / 'cleaned_comments.csv', index=False, encoding='utf-8-sig')
print(f"数据已保存：{OUTPUT_DIR / 'cleaned_movies.csv'} 和 {OUTPUT_DIR / 'cleaned_comments.csv'}")

# ========== 8. 数据字典 ==========
def generate_data_dictionary(df, name):
    rows = []
    for col in df.columns:
        rows.append({
            '表名': name,
            '字段名': col,
            '数据类型': str(df[col].dtype),
            '非空数量': df[col].count(),
            '唯一值数量': df[col].nunique(),
            '示例值': str(df[col].dropna().iloc[0])[:50] if df[col].count() > 0 else ''
        })
    return pd.DataFrame(rows)

dict_df = pd.concat([
    generate_data_dictionary(movies, 'cleaned_movies'),
    generate_data_dictionary(comments, 'cleaned_comments')
], ignore_index=True)
try:
    dict_df.to_excel(OUTPUT_DIR / 'data_dictionary.xlsx', index=False)
    print(f"数据字典已保存至 {OUTPUT_DIR / 'data_dictionary.xlsx'}")
except ImportError:
    dict_df.to_csv(OUTPUT_DIR / 'data_dictionary.csv', index=False, encoding='utf-8-sig')
    print(f"未安装 openpyxl，数据字典已改存为 {OUTPUT_DIR / 'data_dictionary.csv'}")
print("\n全部完成！")
