import pandas as pd
import sqlite3
import random

# 1. 读取原始数据
movies_raw = pd.read_csv(r'D:\homework\calculate\data\movie_10.csv')
conn = sqlite3.connect(r'D:\homework\calculate\data\douban.db')
movie_db = pd.read_sql_query("SELECT * FROM movie", conn)
comments_raw = pd.read_sql_query("SELECT * FROM comment", conn)
conn.close()

# 2. 从 movie_db 中随机选择 5 部电影（确保它们有评论）
# 先找出有评论的电影ID
commented_ids = comments_raw['MOVIEID'].dropna().unique()
available_ids = [mid for mid in commented_ids if mid in movie_db['ID'].values]
selected_ids = random.sample(list(available_ids), min(5, len(available_ids)))
print(f"选中的电影ID: {selected_ids}")

# 3. 筛选 movie_db 和 movies_raw 中的这些电影
movie_db_sub = movie_db[movie_db['ID'].isin(selected_ids)].copy()
# movies_raw 中可能没有这些电影（通过电影名匹配），如果希望测试包括合并步骤，可以保留 movies_raw 全部
# 但为了简单，我们直接使用 movie_db_sub 作为最终的电影主表（跳过合并）
# 如果你希望测试合并逻辑，需要保留 movies_raw 并从中找到对应的电影行
movies_raw_sub = movies_raw[movies_raw['电影名'].isin(movie_db_sub['NAME'])].copy()

# 4. 筛选评论：只保留属于 selected_ids 的评论，并限制每条电影最多 100 条
comments_sub = comments_raw[comments_raw['MOVIEID'].isin(selected_ids)].copy()
comments_sub = comments_sub.groupby('MOVIEID').head(100)  # 每部电影最多100条
print(f"抽取评论总数: {len(comments_sub)}")

# 5. 保存为测试文件
movies_raw_sub.to_csv('test_movies.csv', index=False, encoding='utf-8-sig')
movie_db_sub.to_csv('test_movie_db.csv', index=False)  # 保存 movie 子表供合并
comments_sub.to_csv('test_comments.csv', index=False, encoding='utf-8-sig')

# 6. 可选：创建一个新的 SQLite 数据库，包含这两个表
test_conn = sqlite3.connect('test_douban.db')
movie_db_sub.to_sql('movie', test_conn, if_exists='replace', index=False)
comments_sub.to_sql('comment', test_conn, if_exists='replace', index=False)
test_conn.close()
print("微型测试数据集已生成：test_movies.csv, test_comments.csv, test_douban.db")