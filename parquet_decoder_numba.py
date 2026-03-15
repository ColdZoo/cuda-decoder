from numba import cuda
import numpy as np
import pyarrow.parquet as pq
import time

@cuda.jit
def dict_lookup_kernel(indices, dictionary, dict_offsets, output, output_offsets, count):
    """Dictionary 查找 kernel - 每个线程处理一个索引"""
    idx = cuda.grid(1)
    
    if idx < count:
        dict_idx = indices[idx]
        start = dict_offsets[dict_idx]
        end = dict_offsets[dict_idx + 1]
        out_start = output_offsets[idx]
        
        # 拷贝字符串
        for i in range(start, end):
            output[out_start + i - start] = dictionary[i]

def decode_dict_column_gpu(parquet_file, column_name):
    """使用 GPU 解码 Dictionary 编码的字符串列"""
    pf = pq.ParquetFile(parquet_file)
    table = pf.read_row_group(0, columns=[column_name])
    column = table.column(column_name)

    if column.num_chunks == 0:
        return []

    result = []

    for chunk_idx in range(column.num_chunks):
        chunk = column.chunk(chunk_idx)

        if hasattr(chunk, 'dictionary') and hasattr(chunk, 'indices'):
            dictionary = chunk.dictionary.to_pylist()
            indices = chunk.indices.to_numpy().astype(np.int32)

            dict_str = ''.join(dictionary)
            dict_bytes = np.frombuffer(dict_str.encode('utf-8'), dtype=np.uint8)
            dict_offsets = np.zeros(len(dictionary) + 1, dtype=np.int32)

            offset = 0
            for i, s in enumerate(dictionary):
                dict_offsets[i] = offset
                offset += len(s.encode('utf-8'))
            dict_offsets[-1] = offset

            output_offsets = np.zeros(len(indices), dtype=np.int32)
            total_size = 0
            for i, idx in enumerate(indices):
                output_offsets[i] = total_size
                total_size += dict_offsets[idx + 1] - dict_offsets[idx]

            output = np.zeros(total_size, dtype=np.uint8)

            d_indices = cuda.to_device(indices)
            d_dict = cuda.to_device(dict_bytes)
            d_dict_offsets = cuda.to_device(dict_offsets)
            d_output = cuda.to_device(output)
            d_output_offsets = cuda.to_device(output_offsets)

            threads_per_block = 256
            blocks = (len(indices) + threads_per_block - 1) // threads_per_block

            dict_lookup_kernel[blocks, threads_per_block](
                d_indices, d_dict, d_dict_offsets,
                d_output, d_output_offsets, len(indices)
            )

            d_output.copy_to_host(output)

            for i in range(len(indices)):
                start = output_offsets[i]
                if i < len(indices) - 1:
                    end = output_offsets[i + 1]
                else:
                    end = total_size
                result.append(output[start:end].tobytes().decode('utf-8'))
        else:
            result.extend(chunk.to_pylist())

    return result

if __name__ == '__main__':
    print("Parquet GPU 解码器测试")
