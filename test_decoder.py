import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import time
from rle_decoder_numba import rle_decode_gpu
from parquet_decoder_numba import decode_dict_column_gpu

print("=" * 60)
print("CUDA Parquet 解码器测试")
print("=" * 60)

# 测试 1: RLE 解码
print("\n测试 1: RLE 解码")
test_data = bytes([0x06, 0x03, 0x07, 0x01, 0x02, 0x03])
result = rle_decode_gpu(test_data)
expected = [3, 3, 3, 1, 2, 3]
print(f"结果: {result}")
print(f"预期: {expected}")
print(f"✓ 通过" if list(result) == expected else "✗ 失败")

# 测试 2: 创建测试 Parquet 文件
print("\n测试 2: 创建测试数据")
data = {
    'id': range(1000),
    'category': ['Apple', 'Banana', 'Cherry', 'Date'] * 250
}
df = pd.DataFrame(data)
table = pa.Table.from_pandas(df)
pq.write_table(table, 'test.parquet', compression=None, use_dictionary=['category'])
print("✓ 测试文件已创建")

# 测试 3: GPU 解码
print("\n测试 3: GPU Dictionary 解码")
start = time.time()
result_gpu = decode_dict_column_gpu('test.parquet', 'category')
gpu_time = time.time() - start
print(f"GPU 解码耗时: {gpu_time:.4f} 秒")
print(f"解码行数: {len(result_gpu)}")
print(f"前10个结果: {result_gpu[:10]}")

# 测试 4: CPU 对比
print("\n测试 4: CPU 解码对比")
start = time.time()
pf = pq.ParquetFile('test.parquet')
table = pf.read_row_group(0, columns=['category'])
result_cpu = table.column('category').to_pylist()
cpu_time = time.time() - start
print(f"CPU 解码耗时: {cpu_time:.4f} 秒")

# 验证正确性
print(f"\n结果验证: {'✓ 一致' if result_gpu == result_cpu else '✗ 不一致'}")
print(f"性能对比: GPU vs CPU = {cpu_time/gpu_time:.2f}x")

print("\n" + "=" * 60)
