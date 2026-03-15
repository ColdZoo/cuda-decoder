#!/bin/bash
# GPU 监控脚本

echo "GPU 实时监控 (按 Ctrl+C 退出)"
echo "================================"
nvidia-smi dmon -s pucvmet
