import ctypes
import numpy as np
import pyarrow.parquet as pq

# 加载 CUDA 库
lib = ctypes.CDLL('./librle_decoder.so')

# 定义 C 函数接口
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

def decode_dict_column(parquet_file, column_name):
    """解码 Dictionary 编码的字符串列"""
    pf = pq.ParquetFile(parquet_file)
    
    # 读取第一个 row group
    table = pf.read_row_group(0, columns=[column_name])
    column = table.column(column_name)
    
    # 获取 dictionary
    if column.num_chunks > 0:
        chunk = column.chunk(0)
        if hasattr(chunk, 'dictionary'):
            dictionary = chunk.dictionary.to_pylist()
            indices = chunk.indices.to_numpy()
            
            # 使用索引查找字符串
            result = [dictionary[i] for i in indices]
            return result
    
    return []

if __name__ == '__main__':
    # 测试 RLE 解码
    test_data = bytes([0x06, 0x03, 0x05, 0x01, 0x02, 0x03])
    result = rle_decode_gpu(test_data)
    print(f"RLE 解码结果: {result}")
