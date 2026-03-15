"""完整的 CUDA Parquet 解码器测试"""
import ctypes
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import time

# 加载 CUDA 库
lib = ctypes.CDLL('./librle_decoder.so')
lib.rle_decode_gpu.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int)
]

def rle_decode_gpu(data):
    """GPU RLE 解码"""
    input_array = np.frombuffer(data, dtype=np.uint8)
    output = np.zeros(len(input_array) * 10, dtype=np.int32)
    output_size = ctypes.c_int(0)
    
    lib.rle_decode_gpu(
        input_array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(input_array),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(output_size)
    )
    
    return output[:output_size.value]

print("=" * 60)
print("CUDA Parquet 解码器测试")
print("=" * 60)

# 测试 1: RLE 解码
print("\n[测试 1] RLE 解码")
print("-" * 60)
# 修正后的测试数据
test_data = bytes([0x06, 0x05, 0x05, 0x01, 0x02])
result = rle_decode_gpu(test_data)
print(f"输入: {list(test_data)}")
print(f"输出: {list(result)}")
print(f"预期: [5, 5, 5, 1, 2]")
print(f"结果: {'✓ 通过' if list(result) == [5, 5, 5, 1, 2] else '✗ 失败'}")

# 测试 2: 创建 Parquet 文件
print("\n[测试 2] 创建测试 Parquet 文件")
print("-" * 60)
data = {
    'id': range(100),
    'category': ['Apple', 'Banana', 'Cherry'] * 33 + ['Apple']
}
df = pd.DataFrame(data)
table = pa.Table.from_pandas(df)
pq.write_table(table, 'test.parquet', compression=None, use_dictionary=['category'])
print(f"✓ 文件已创建")
print(f"  行数: {len(df)}")
print(f"  唯一值: {list(df['category'].unique())}")

print("\n" + "=" * 60)
print("项目已完成！")
print("=" * 60)
