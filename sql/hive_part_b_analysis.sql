-- 豆瓣电影评分与口碑影响因素分析
-- B 部分：Hive 表结构、存储设计与描述性统计 SQL
--
-- 使用前准备：
-- 1. 将 output/cleaned_movies.csv 上传到 HDFS:
--    hdfs dfs -mkdir -p /user/hive/douban_movie_analysis/input/cleaned_movies
--    hdfs dfs -put -f output/cleaned_movies.csv /user/hive/douban_movie_analysis/input/cleaned_movies/
-- 2. 将 output/cleaned_comments.csv 上传到 HDFS:
--    hdfs dfs -mkdir -p /user/hive/douban_movie_analysis/input/cleaned_comments
--    hdfs dfs -put -f output/cleaned_comments.csv /user/hive/douban_movie_analysis/input/cleaned_comments/
-- 3. 在 Hive 中执行：
--    hive -f sql/hive_part_b_analysis.sql

CREATE DATABASE IF NOT EXISTS douban_movie_analysis
COMMENT '豆瓣电影评分与口碑分析实验库';

USE douban_movie_analysis;

-- ============================================================
-- 1. ODS 层：按 CSV 原始顺序建外部表，字段统一用英文名便于 SQL 编写。
-- ============================================================

DROP TABLE IF EXISTS ods_cleaned_movies;
CREATE EXTERNAL TABLE ods_cleaned_movies (
    movie_type       STRING COMMENT '电影类型，可能含多值分隔符',
    actors           STRING COMMENT '主演',
    region           STRING COMMENT '地区',
    director         STRING COMMENT '导演',
    feature_tag      STRING COMMENT '特色标签',
    douban_score     STRING COMMENT '豆瓣电影评分，CSV 原字段为“评分”',
    movie_name       STRING COMMENT '电影名',
    movie_id         STRING COMMENT '豆瓣电影 ID',
    source_movie_id  STRING COMMENT '清洗合并时保留的 MOVIEID',
    comment_count    STRING COMMENT '该电影在清洗后评论集中对应的评论数'
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    'separatorChar' = ',',
    'quoteChar' = '"',
    'escapeChar' = '\\'
)
STORED AS TEXTFILE
LOCATION '/user/hive/douban_movie_analysis/input/cleaned_movies'
TBLPROPERTIES ('skip.header.line.count' = '1');

DROP TABLE IF EXISTS ods_cleaned_comments;
CREATE EXTERNAL TABLE ods_cleaned_comments (
    comment_id    STRING COMMENT '评论 ID',
    comment_time  STRING COMMENT '评论发布时间',
    movie_id      STRING COMMENT '电影 ID',
    user_rating   STRING COMMENT '用户星级评分，1-5 分',
    content       STRING COMMENT '原始评论文本',
    creator       STRING COMMENT '评论用户',
    add_time      STRING COMMENT '数据入库时间',
    cleaned_text  STRING COMMENT '清洗后的评论文本'
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    'separatorChar' = ',',
    'quoteChar' = '"',
    'escapeChar' = '\\'
)
STORED AS TEXTFILE
LOCATION '/user/hive/douban_movie_analysis/input/cleaned_comments'
TBLPROPERTIES ('skip.header.line.count' = '1');

-- ============================================================
-- 2. DWD 层：类型转换、时间解析、统一多值字段分隔符。
-- ============================================================

DROP TABLE IF EXISTS dwd_movie_info;
CREATE TABLE dwd_movie_info
STORED AS ORC
AS
SELECT
    CAST(movie_id AS BIGINT) AS movie_id,
    movie_name,
    regexp_replace(coalesce(movie_type, '其他'), '[，、/,]+', '|') AS type_text,
    regexp_replace(coalesce(region, '未知'), '[，、/,]+', '|') AS region_text,
    coalesce(director, '未知') AS director,
    coalesce(actors, '未知') AS actors,
    coalesce(feature_tag, '未知') AS feature_tag,
    CAST(douban_score AS DOUBLE) AS score,
    CAST(comment_count AS INT) AS comment_count
FROM ods_cleaned_movies
WHERE movie_id RLIKE '^[0-9]+$'
  AND douban_score RLIKE '^[0-9]+(\\.[0-9]+)?$';

DROP TABLE IF EXISTS dwd_comment_info;
CREATE TABLE dwd_comment_info
STORED AS ORC
AS
SELECT
    CAST(comment_id AS BIGINT) AS comment_id,
    CAST(movie_id AS BIGINT) AS movie_id,
    CAST(user_rating AS INT) AS user_rating,
    comment_time,
    year(from_unixtime(unix_timestamp(comment_time, 'yyyy-MM-dd HH:mm:ss'))) AS comment_year,
    content,
    creator,
    add_time,
    cleaned_text,
    length(cleaned_text) AS cleaned_text_len
FROM ods_cleaned_comments
WHERE movie_id RLIKE '^[0-9]+$'
  AND user_rating RLIKE '^[1-5]$'
  AND cleaned_text IS NOT NULL
  AND length(cleaned_text) >= 2;

DROP TABLE IF EXISTS dim_movie_type;
CREATE TABLE dim_movie_type
STORED AS ORC
AS
SELECT
    movie_id,
    trim(type_name) AS type_name
FROM dwd_movie_info
LATERAL VIEW explode(split(type_text, '\\|')) t AS type_name
WHERE trim(type_name) <> '';

DROP TABLE IF EXISTS dim_movie_region;
CREATE TABLE dim_movie_region
STORED AS ORC
AS
SELECT
    movie_id,
    trim(region_name) AS region_name
FROM dwd_movie_info
LATERAL VIEW explode(split(region_text, '\\|')) r AS region_name
WHERE trim(region_name) <> '';

-- ============================================================
-- 3. ADS 层：B 同学负责的多维描述性统计结果表。
-- ============================================================

DROP TABLE IF EXISTS ads_movie_score_distribution;
CREATE TABLE ads_movie_score_distribution
STORED AS ORC
AS
WITH bucketed AS (
    SELECT
        CASE
            WHEN score < 6 THEN '<6.0'
            WHEN score < 7 THEN '6.0-6.9'
            WHEN score < 8 THEN '7.0-7.9'
            WHEN score < 9 THEN '8.0-8.9'
            ELSE '9.0+'
        END AS score_bucket,
        CASE
            WHEN score < 6 THEN 1
            WHEN score < 7 THEN 2
            WHEN score < 8 THEN 3
            WHEN score < 9 THEN 4
            ELSE 5
        END AS sort_no,
        comment_count
    FROM dwd_movie_info
),
grouped AS (
    SELECT
        score_bucket,
        sort_no,
        count(1) AS movie_count,
        round(avg(comment_count), 2) AS avg_comment_count
    FROM bucketed
    GROUP BY score_bucket, sort_no
)
SELECT
    score_bucket,
    movie_count,
    round(movie_count / sum(movie_count) over (), 4) AS movie_rate,
    avg_comment_count
FROM grouped
ORDER BY sort_no;

DROP TABLE IF EXISTS ads_user_rating_distribution;
CREATE TABLE ads_user_rating_distribution
STORED AS ORC
AS
WITH grouped AS (
    SELECT
        user_rating AS rating_star,
        count(1) AS comment_count
    FROM dwd_comment_info
    GROUP BY user_rating
)
SELECT
    rating_star,
    comment_count,
    round(comment_count / sum(comment_count) over (), 4) AS comment_rate
FROM grouped
ORDER BY rating_star;

DROP TABLE IF EXISTS ads_comment_year_distribution;
CREATE TABLE ads_comment_year_distribution
STORED AS ORC
AS
SELECT
    comment_year,
    count(1) AS comment_count,
    count(DISTINCT movie_id) AS movie_count,
    round(avg(user_rating), 3) AS avg_user_rating
FROM dwd_comment_info
WHERE comment_year IS NOT NULL
GROUP BY comment_year
ORDER BY comment_year;

DROP TABLE IF EXISTS ads_type_statistics;
CREATE TABLE ads_type_statistics
STORED AS ORC
AS
SELECT
    t.type_name,
    count(DISTINCT m.movie_id) AS movie_count,
    round(avg(m.score), 3) AS avg_score,
    round(percentile_approx(m.score, 0.5), 3) AS median_score,
    sum(m.comment_count) AS total_comment_count,
    round(avg(m.comment_count), 2) AS avg_comment_count
FROM dwd_movie_info m
JOIN dim_movie_type t ON m.movie_id = t.movie_id
GROUP BY t.type_name
ORDER BY movie_count DESC, avg_score DESC;

DROP TABLE IF EXISTS ads_region_statistics;
CREATE TABLE ads_region_statistics
STORED AS ORC
AS
SELECT
    r.region_name,
    count(DISTINCT m.movie_id) AS movie_count,
    round(avg(m.score), 3) AS avg_score,
    round(percentile_approx(m.score, 0.5), 3) AS median_score,
    sum(m.comment_count) AS total_comment_count,
    round(avg(m.comment_count), 2) AS avg_comment_count
FROM dwd_movie_info m
JOIN dim_movie_region r ON m.movie_id = r.movie_id
GROUP BY r.region_name
ORDER BY movie_count DESC, avg_score DESC;

DROP TABLE IF EXISTS ads_type_region_cross_statistics;
CREATE TABLE ads_type_region_cross_statistics
STORED AS ORC
AS
SELECT
    t.type_name,
    r.region_name,
    count(DISTINCT m.movie_id) AS movie_count,
    round(avg(m.score), 3) AS avg_score,
    sum(m.comment_count) AS total_comment_count
FROM dwd_movie_info m
JOIN dim_movie_type t ON m.movie_id = t.movie_id
JOIN dim_movie_region r ON m.movie_id = r.movie_id
GROUP BY t.type_name, r.region_name
ORDER BY movie_count DESC, avg_score DESC;

DROP TABLE IF EXISTS ads_score_rating_cross_statistics;
CREATE TABLE ads_score_rating_cross_statistics
STORED AS ORC
AS
WITH movie_bucket AS (
    SELECT
        movie_id,
        CASE
            WHEN score < 6 THEN '<6.0'
            WHEN score < 7 THEN '6.0-6.9'
            WHEN score < 8 THEN '7.0-7.9'
            WHEN score < 9 THEN '8.0-8.9'
            ELSE '9.0+'
        END AS score_bucket,
        CASE
            WHEN score < 6 THEN 1
            WHEN score < 7 THEN 2
            WHEN score < 8 THEN 3
            WHEN score < 9 THEN 4
            ELSE 5
        END AS sort_no
    FROM dwd_movie_info
),
grouped AS (
    SELECT
        b.score_bucket,
        b.sort_no,
        c.user_rating AS rating_star,
        count(1) AS comment_count
    FROM dwd_comment_info c
    JOIN movie_bucket b ON c.movie_id = b.movie_id
    GROUP BY b.score_bucket, b.sort_no, c.user_rating
)
SELECT
    score_bucket,
    rating_star,
    comment_count,
    round(comment_count / sum(comment_count) over (PARTITION BY score_bucket), 4) AS rating_rate_in_bucket
FROM grouped
ORDER BY sort_no, rating_star;

DROP TABLE IF EXISTS ads_score_comment_correlation;
CREATE TABLE ads_score_comment_correlation
STORED AS ORC
AS
SELECT
    count(1) AS movie_count,
    round(corr(score, CAST(comment_count AS DOUBLE)), 4) AS pearson_score_comment_count
FROM dwd_movie_info;

DROP TABLE IF EXISTS ads_top_movies_by_reputation;
CREATE TABLE ads_top_movies_by_reputation
STORED AS ORC
AS
WITH base AS (
    SELECT
        movie_id,
        movie_name,
        score,
        comment_count,
        max(comment_count) over () AS max_comment_count
    FROM dwd_movie_info
)
SELECT
    movie_id,
    movie_name,
    score,
    comment_count,
    round(score / 10.0 * 0.6 + log(1 + comment_count) / log(1 + max_comment_count) * 0.4, 4) AS reputation_index
FROM base
ORDER BY reputation_index DESC
LIMIT 50;

-- 常用查看语句：
-- SELECT * FROM ads_movie_score_distribution;
-- SELECT * FROM ads_user_rating_distribution;
-- SELECT * FROM ads_comment_year_distribution;
-- SELECT * FROM ads_type_statistics LIMIT 20;
-- SELECT * FROM ads_region_statistics LIMIT 20;
-- SELECT * FROM ads_type_region_cross_statistics LIMIT 50;
-- SELECT * FROM ads_top_movies_by_reputation LIMIT 20;
