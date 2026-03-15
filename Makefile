NVCC = nvcc
CFLAGS = -shared -Xcompiler -fPIC

all: librle_decoder.so

librle_decoder.so: rle_decoder.cu
	$(NVCC) $(CFLAGS) -o librle_decoder.so rle_decoder.cu

clean:
	rm -f librle_decoder.so

test: librle_decoder.so
	python3 parquet_decoder.py
