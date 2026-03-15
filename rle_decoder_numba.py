from numba import cuda
import numpy as np

@cuda.jit
def rle_decode_kernel(input_data, input_size, output, output_size):
    """RLE 解码 CUDA kernel"""
    out_idx = 0
    in_idx = 0
    
    while in_idx < input_size:
        header = input_data[in_idx]
        in_idx += 1

        if (header & 1) == 0:
            # Run: 重复值
            run_length = header >> 1
            if in_idx >= input_size:
                break

            value = input_data[in_idx]
            in_idx += 1
            for i in range(run_length):
                if out_idx < output.shape[0]:
                    output[out_idx] = value
                    out_idx += 1
        else:
            # Literal: 字面量
            literal_count = header >> 1
            for i in range(literal_count):
                if in_idx >= input_size:
                    break
                if out_idx < output.shape[0]:
                    output[out_idx] = input_data[in_idx]
                    out_idx += 1
                in_idx += 1

    output_size[0] = out_idx

def rle_decode_gpu(data):
    """GPU RLE 解码接口"""
    input_array = np.frombuffer(data, dtype=np.uint8)
    output = np.zeros(len(input_array) * 10, dtype=np.int32)
    output_size = np.zeros(1, dtype=np.int32)
    
    # 传输到 GPU
    d_input = cuda.to_device(input_array)
    d_output = cuda.to_device(output)
    d_size = cuda.to_device(output_size)
    
    # 执行 kernel
    rle_decode_kernel[1, 1](d_input, len(input_array), d_output, d_size)
    
    # 传回 CPU
    d_output.copy_to_host(output)
    d_size.copy_to_host(output_size)
    
    return output[:output_size[0]]

if __name__ == '__main__':
    # 测试
    test_data = bytes([0x06, 0x03, 0x07, 0x01, 0x02, 0x03])
    result = rle_decode_gpu(test_data)
    print(f"RLE 解码结果: {result}")
    print(f"预期: [3, 3, 3, 1, 2, 3]")
