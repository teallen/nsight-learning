# CUDA Nsight 性能分析教学 Demo

这个项目演示了如何编写和分析 CUDA 程序性能。它包含两个矩阵乘法 Kernel：
1.  **Naive (朴素版)**: 性能受限于全局内存带宽。
2.  **Shared Memory (优化版)**: 使用共享内存分块优化，大幅减少全局内存访问。

我们将使用 NVIDIA 的两个核心分析工具：
-   **Nsight Systems (`nsys`)**: 宏观分析，看时间轴。
-   **Nsight Compute (`ncu`)**: 微观分析，看 Kernel 内部瓶颈。

## 1. 编译代码

使用 `Makefile` 编译，已包含 `-lineinfo`（用于源码映射）和 NVTX 库链接。

```bash
make
```

生成的可执行文件为 `matrix_mul`。

## 2. Nsight Systems (nsys) - 宏观分析

**目标**：查看 CPU/GPU 时间线，确认 GPU 工作负载和内存拷贝耗时。

### 运行命令
```bash
# 运行分析并生成报告 report_nsys.nsys-rep
# --stats=true 会在终端直接打印简要统计
nsys profile --stats=true --output=report_nsys ./matrix_mul
```

### 如何看结果
1.  在桌面端打开 **NVIDIA Nsight Systems**。
2.  打开 `report_nsys.nsys-rep` 文件。
3.  **Timeline 视图**:
    *   在 "NVTX" 行中找到 "Naive Kernel Execution" 和 "Optimized Kernel Execution"。
    *   直观对比两个色块的长度（优化版应该短很多）。
    *   检查 "CUDA HW" 行，确认 Kernel 之间是否有巨大的间隙（CPU 准备开销）。

## 3. Nsight Compute (ncu) - 微观分析

**目标**：深入 Kernel 内部，分析是**计算密集型**还是**内存密集型**，查看具体的指令停顿原因。

### 运行命令
此命令会收集详细指标（Sol, Memory, Scheduler 等），运行时间可能较长。

```bash
# --set full: 收集全量指标
# -o report_ncu: 输出报告文件名
# --f: 强制覆盖已存在的文件
ncu --set full -o report_ncu --f ./matrix_mul
```

### 如何看结果
1.  在桌面端打开 **NVIDIA Nsight Compute**。
2.  打开 `report_ncu.ncu-rep` 文件。
3.  **Summary 页**: 选择 `matrixMulNaive` 和 `matrixMulShared` 进行对比。
4.  **GPU Speed of Light (SOL)**:
    *   **Memory [%]**: 如果很高 (>60%) 且 Compute [%] 很低，说明是内存瓶颈（Naive 版通常如此）。
    *   **Compute [%]**: 优化版应该能看到这个数值提升。
5.  **Source 页**:
    *   点击 "Source" 标签。
    *   查看代码行旁边的 **Sampling Data**。
    *   Naive 版中，全局内存读取的代码行通常会有大量的 "Long Scoreboard" 停顿（等待内存）。

## 清理

```bash
make clean
```
