import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# 创建测试数据
data = {
    'id': range(100),
    'category': ['A', 'B', 'C', 'A', 'B'] * 20
}

df = pd.DataFrame(data)
table = pa.Table.from_pandas(df)

# 写入 Parquet，使用 Dictionary 编码
pq.write_table(
    table, 
    'test_data.parquet',
    compression=None,
    use_dictionary=['category']
)

print("测试数据已创建: test_data.parquet")
