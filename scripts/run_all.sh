#!/usr/bin/env bash
# 一键复现全部基线实验
set -e
cd "$(dirname "$0")/.."
python scripts/gen_data.py
python ml/train.py --all
echo "基线结果已写入 reports/，启动服务: python app/main.py"