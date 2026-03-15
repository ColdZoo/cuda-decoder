#include <cuda_runtime.h>
#include <cstdint>
#include <stdio.h>

__global__ void rle_decode_kernel(
    const uint8_t* input,
    int input_size,
    int* output,
    int* output_size
) {
    int out_idx = 0;
    int in_idx = 0;
    
    while (in_idx < input_size) {
        uint8_t header = input[in_idx++];
        
        if ((header & 1) == 0) {
            int run_length = header >> 1;
            int value = input[in_idx++];
            for (int i = 0; i < run_length; i++) {
                output[out_idx++] = value;
            }
        } else {
            int literal_count = header >> 1;
            for (int i = 0; i < literal_count; i++) {
                output[out_idx++] = input[in_idx++];
            }
        }
    }
    
    *output_size = out_idx;
}

extern "C" {
    void rle_decode_gpu(
        const uint8_t* h_input,
        int input_size,
        int* h_output,
        int* output_size
    ) {
        uint8_t* d_input;
        int* d_output;
        int* d_output_size;
        
        cudaMalloc(&d_input, input_size);
        cudaMalloc(&d_output, input_size * 10);
        cudaMalloc(&d_output_size, sizeof(int));
        
        cudaMemcpy(d_input, h_input, input_size, cudaMemcpyHostToDevice);
        
        rle_decode_kernel<<<1, 1>>>(d_input, input_size, d_output, d_output_size);
        
        cudaMemcpy(output_size, d_output_size, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_output, d_output, (*output_size) * sizeof(int), cudaMemcpyDeviceToHost);
        
        cudaFree(d_input);
        cudaFree(d_output);
        cudaFree(d_output_size);
    }
}
