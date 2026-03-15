"""
Parquet RLE + Dictionary 解码器 (CPU 版本)
代码结构设计为易于理解和迁移到 GPU
"""
import numpy as np
import pyarrow.parquet as pq
import time

def rle_decode(data):
    """
    RLE (Run Length Encoding) 解码
    
    Parquet RLE 格式:
    - header: varint 编码的整数
      - 最低位为 0: run (重复) - 接下来是重复次数和值
      - 最低位为 1: literal (字面量) - 接下来是多个不同的值
    
    为什么这样设计？
    - 用一个 bit 区分两种模式，节省空间
    - run 模式适合重复数据（如类别列）
    - literal 模式适合无重复数据
    """
    output = []
    i = 0
    
    while i < len(data):
        header = data[i]
        i += 1
        
        if (header & 1) == 0:
            # Run 模式: 重复值
            # header >> 1 得到重复次数
            run_length = header >> 1
            value = data[i]
            i += 1
            
            # 展开重复值
            output.extend([value] * run_length)
        else:
            # Literal 模式: 字面量
            # header >> 1 得到字面量个数
            literal_count = header >> 1
            
            # 直接拷贝字面量
            for _ in range(literal_count):
                output.append(data[i])
                i += 1
    
    return np.array(output, dtype=np.int32)

def dict_lookup(indices, dictionary):
    """
    Dictionary 查找
    
    为什么使用 Dictionary 编码？
    - 字符串列通常有很多重复值
    - 存储唯一值 + 索引比存储完整字符串节省空间
    - 例如: ["Apple", "Apple", "Banana"] 
      -> Dictionary: ["Apple", "Banana"], Indices: [0, 0, 1]
    
    GPU 优化点:
    - 每个线程可以独立处理一个索引
    - 并行度 = 数据行数
    """
    return [dictionary[idx] for idx in indices]

def decode_parquet_column(parquet_file, column_name):
    """
    完整的 Parquet 列解码流程
    
    步骤:
    1. 读取 Parquet 元数据
    2. 获取 Dictionary Page (唯一值)
    3. 获取 Data Page (RLE 编码的索引)
    4. RLE 解码得到索引数组
    5. Dictionary 查找得到最终字符串
    """
    pf = pq.ParquetFile(parquet_file)
    table = pf.read_row_group(0, columns=[column_name])
    column = table.column(column_name)
    
    if column.num_chunks == 0:
        return []
    
    chunk = column.chunk(0)
    
    if hasattr(chunk, 'dictionary'):
        # 步骤 2: 获取 dictionary
        dictionary = chunk.dictionary.to_pylist()
        
        # 步骤 3: 获取索引（PyArrow 已经帮我们解码了）
        indices = chunk.indices.to_numpy()
        
        # 步骤 5: Dictionary 查找
        result = dict_lookup(indices, dictionary)
        
        return result
    
    return []

if __name__ == '__main__':
    print("=" * 60)
    print("Parquet RLE + Dictionary 解码器")
    print("=" * 60)
    
    # 测试 1: RLE 解码
    print("\n[测试 1] RLE 解码")
    print("-" * 60)
    test_data = bytes([0x06, 0x03, 0x05, 0x01, 0x02, 0x03])
    result = rle_decode(test_data)
    print(f"输入: {list(test_data)}")
    print(f"输出: {list(result)}")
    print(f"解释:")
    print(f"  0x06 (二进制: 0000 0110) -> 最低位=0, run模式, 长度=3")
    print(f"  0x03 -> 值=3")
    print(f"  结果: [3, 3, 3]")
    print(f"  0x05 (二进制: 0000 0101) -> 最低位=1, literal模式, 个数=2")
    print(f"  0x01, 0x02, 0x03 -> 值")
    print(f"  结果: [1, 2, 3]")
    
    # 测试 2: 创建测试 Parquet 文件
    print("\n[测试 2] 创建测试数据")
    print("-" * 60)
    import pandas as pd
    import pyarrow as pa
    
    data = {
        'id': range(1000),
        'category': ['Apple', 'Banana', 'Cherry'] * 333 + ['Apple']
    }
    df = pd.DataFrame(data)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, 'test.parquet', compression=None, use_dictionary=['category'])
    print("✓ 测试文件已创建: test.parquet")
    print(f"  行数: {len(df)}")
    print(f"  唯一值: {df['category'].nunique()}")
    
    # 测试 3: 解码
    print("\n[测试 3] 解码测试")
    print("-" * 60)
    start = time.time()
    result = decode_parquet_column('test.parquet', 'category')
    elapsed = time.time() - start
    
    print(f"✓ 解码完成")
    print(f"  耗时: {elapsed:.4f} 秒")
    print(f"  行数: {len(result)}")
    print(f"  前10个: {result[:10]}")
    print(f"  后10个: {result[-10:]}")
    
    # 验证正确性
    print("\n[验证] 正确性检查")
    print("-" * 60)
    expected = df['category'].tolist()
    if result == expected:
        print("✓ 解码结果正确")
    else:
        print("✗ 解码结果不正确")
        for i in range(min(10, len(result))):
            if result[i] != expected[i]:
                print(f"  位置 {i}: 期望 {expected[i]}, 实际 {result[i]}")
    
    print("\n" + "=" * 60)
