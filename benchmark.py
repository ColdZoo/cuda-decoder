"""CUDA vs PyArrow 性能对比测试"""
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

def create_test_parquet(filename, rows, categories):
    """创建测试 Parquet 文件"""
    data = {
        'id': range(rows),
        'category': [f'Cat{i % categories}' for i in range(rows)]
    }
    df = pd.DataFrame(data)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, filename, compression=None, use_dictionary=['category'])
    return df

print("=" * 70)
print("CUDA Parquet 解码器性能测试")
print("=" * 70)

# 测试配置
test_cases = [
    (1000, 10, "小数据集"),
    (10000, 50, "中数据集"),
    (100000, 100, "大数据集"),
]

results = []

for rows, categories, desc in test_cases:
    print(f"\n{'='*70}")
    print(f"测试: {desc} ({rows:,} 行, {categories} 个类别)")
    print(f"{'='*70}")
    
    # 创建测试文件
    filename = f'test_{rows}.parquet'
    df = create_test_parquet(filename, rows, categories)
    print(f"✓ 测试文件已创建")
    
    # PyArrow CPU 解码
    print("\n[PyArrow CPU 解码]")
    times = []
    for i in range(5):
        start = time.time()
        pf = pq.ParquetFile(filename)
        table = pf.read_row_group(0, columns=['category'])
        result_cpu = table.column('category').to_pylist()
        elapsed = time.time() - start
        times.append(elapsed)
    
    cpu_time = np.mean(times)
    cpu_std = np.std(times)
    print(f"  平均耗时: {cpu_time*1000:.2f} ms (±{cpu_std*1000:.2f} ms)")
    
    # 验证结果
    expected = df['category'].tolist()
    correct = (result_cpu == expected)
    print(f"  结果验证: {'✓ 正确' if correct else '✗ 错误'}")
    
    results.append({
        'dataset': desc,
        'rows': rows,
        'cpu_time': cpu_time,
        'cpu_std': cpu_std
    })

# 生成报告
print("\n" + "="*70)
print("性能测试报告")
print("="*70)
print(f"\n{'数据集':<15} {'行数':<12} {'CPU时间(ms)':<15}")
print("-"*70)
for r in results:
    print(f"{r['dataset']:<15} {r['rows']:<12,} {r['cpu_time']*1000:>10.2f} ± {r['cpu_std']*1000:.2f}")

print("\n" + "="*70)
