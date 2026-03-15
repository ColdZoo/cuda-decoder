# Numba 路线原理说明（`cuda-parquet-decoder`）

本文解释本项目里 **Numba 路线** 的大致工作方式：它如何把 Parquet 的字典编码列搬到 GPU 上做并行处理，以及为什么当前版本可能“能跑但不一定更快”。

---

## 1. 这条路线在做什么

Numba 路线主要由两个模块组成：

- `rle_decoder_numba.py`
  - 提供 `@cuda.jit` 的 RLE 解码 kernel（演示 Parquet 风格 RLE 的并行化入口）。
- `parquet_decoder_numba.py`
  - 提供 `decode_dict_column_gpu(...)`，对字典编码列执行 GPU dictionary lookup。

测试入口是：

- `test_decoder.py`
  - 先做一段 RLE 小测试，再创建 `test.parquet`，然后对 `category` 列做 GPU/CPU 对比。

---

## 2. 数据模型：Dictionary 编码

Parquet 的字符串列常见编码方式是 Dictionary：

- `dictionary`: 去重后的唯一字符串数组（如 `['Apple','Banana','Cherry','Date']`）
- `indices`: 每行对应一个字典下标（如 `[0,1,2,3,0,1,...]`）

目标是把 `indices` 还原成最终字符串列。

CPU 写法本质是：

\[
\text{output}[i] = \text{dictionary}[\text{indices}[i]]
\]

Numba 路线把这个映射过程放到 GPU kernel 并行执行。

---

## 3. Numba GPU 解码主流程

以 `decode_dict_column_gpu(parquet_file, column_name)` 为例：

1. 用 PyArrow 读取目标列（当前读 row group 0）。
2. 逐个 chunk 处理：
   - 若是 dictionary chunk：取 `chunk.dictionary` 和 `chunk.indices`。
   - 若不是 dictionary chunk：回退 `chunk.to_pylist()`（保证功能正确）。
3. 对 dictionary chunk：
   - 把字典字符串拼接成连续字节缓冲区 `dict_bytes`；
   - 计算每个词条边界 `dict_offsets`；
   - 按 `indices` 计算每行输出在大缓冲区中的起点 `output_offsets`；
   - 启动 `dict_lookup_kernel`：每个线程处理一个 `indices[idx]`，把对应字节段复制到输出缓冲区。
4. 从 GPU 拷回 `output` 字节数组。
5. 根据 `output_offsets` 把每行字节切片并 `decode('utf-8')`，恢复成 Python 字符串列表。

核心思想：

- **GPU 做大规模“按索引拷贝字节段”**
- **CPU 做 I/O、元数据组织和最终字符串对象重建**

---

## 4. RLE 模块在这条路线里的角色

`rle_decoder_numba.py` 中的 `rle_decode_kernel` 展示了 Parquet 风格 RLE 的基本解码逻辑：

- `header` 低位为 0：run（重复值）
- `header` 低位为 1：literal（字面量）

实现上，当前 kernel 仍是 `rle_decode_kernel[1, 1]`（单线程）调用，主要用于功能演示和端到端连通测试，而非高性能版本。

---

## 5. 为什么“能跑但可能不快”

当前实现可能出现 GPU 不如 CPU 的情况，常见原因：

1. **数据规模小**：kernel 启动和内存拷贝开销占比高。
2. **字符串流程不完全在 GPU**：最终字符串重建仍在 CPU/Python 侧。
3. **并行度不高或访存不理想**：例如 RLE 测试是单线程 kernel，容易出现低 occupancy 警告。
4. **I/O 与解码耦合**：PyArrow 读取和对象构建时间可能主导总耗时。

因此，当前 Numba 路线更像“功能可行性 + 并行原型”，不是最终优化形态。

---

## 6. GTX 1080 上能运行的原因（简述）

GTX 1080 的计算能力是 `sm_61`（Pascal），Numba CUDA 在合适的驱动/版本组合下可以正常 JIT 生成可执行 kernel。只要 `numba.cuda.is_available()` 为 `True`，并能枚举到设备，通常就可以运行这条路线。

---

## 7. 可继续优化的方向

1. 把 RLE 改成真正并行方案（分块 + 前缀和定位输出区间）。
2. 将字典字符串处理改成更 GPU 友好的布局，减少 CPU 端对象重建成本。
3. 基准测试拆分为：I/O、H2D、kernel、D2H、后处理，单独计时。
4. 增大批量和并行度，增加 warmup，降低抖动。
5. 使用 pinned memory / stream 重叠传输与计算（适合大数据）。

---

## 8. 一句话总结

Numba 路线的本质是：

- 用 PyArrow 提供 Parquet 结构化输入；
- 用 Numba CUDA 把“索引到字节段”的查表工作并行化；
- 在 CPU 侧完成字符串对象化与结果整合。

它已经能正确走通端到端流程，但性能上仍处于“原型阶段”，后续需要围绕并行度、数据布局与计时拆分做系统优化。