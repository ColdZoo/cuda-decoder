# CUDA Parquet 解码器

使用 CUDA 加速 Parquet 文件的 RLE + Dictionary 编码解码。

## 项目结构

```
cuda-parquet-decoder/
├── rle_decoder.cu              # CUDA RLE 解码 kernel
├── parquet_decoder.py          # Python 接口（CUDA 版本）
├── parquet_decoder_cpu.py      # CPU 参考实现
├── test_complete.py            # 完整测试
├── Makefile                    # 编译配置
└── README.md
```

## 功能

- ✅ RLE (Run Length Encoding) GPU 解码
- ✅ Dictionary 编码支持
- ✅ 未压缩 Parquet 文件读取

## 编译

```bash
make
```

## 运行测试

```bash
python3 test_complete.py
```

## 代码说明

### RLE 编码格式

Parquet 使用 RLE 压缩重复数据：
- **Run 模式**: header 最低位=0，存储重复次数和值
- **Literal 模式**: header 最低位=1，存储多个不同的值

### CUDA Kernel

`rle_decode_kernel` 在 GPU 上解码 RLE 数据：
- 单线程版本（简化实现）
- 可扩展为并行版本

## 学习要点

1. **为什么使用 RLE？** 压缩重复数据，节省存储空间
2. **为什么使用 Dictionary？** 字符串列通常有大量重复值
3. **GPU 优化机会？** Dictionary 查找可以完全并行化

## 环境要求

- CUDA Toolkit 12.0+
- Python 3.8+
- PyArrow
- GTX 1080 或更新的 GPU
