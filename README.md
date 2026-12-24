# nano-areal v0.3 · archon

Apple Silicon（M4/M5）上的 Rust 训推一体多模态 RL 运行时：Qwen3-VL、Qwen2.5-Omni；MLX 后端；单进程推理 + QLoRA 训练 + RL。

v0.2（Python）见 tag [`v0.2`](https://github.com/CormickKneey/nano-areal/tree/v0.2)。开发规范见 [AGENTS.md](AGENTS.md)。

## 构建

macOS 26.2+ SDK（Xcode 26.2+）、Metal Toolchain、Rust 1.94+、cmake。

```sh
git clone --recurse-submodules https://github.com/CormickKneey/nano-areal && cd nano-areal
cargo build --release -p archon-cli
codesign -f -s - target/release/archon
```

## 使用

```sh
./target/release/archon probe --gemm --bandwidth
./target/release/archon parity --backend mlx
./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8000
./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8000 --train --out runs/agent
./target/release/archon rl --model mlx-community/Qwen3-VL-4B-Instruct-4bit --train <train.parquet> --test <test.parquet> --out runs/rl
./target/release/archon bench serve --url http://127.0.0.1:8000 --model <id> --out bench/out/archon.json
./target/release/archon bench gate bench/out/archon.json --baseline bench/results/m0/*.json
```

| 智能体 | 入口 |
|---|---|
| mini-skydive（Rust，酒馆战棋在线 RL） | `cargo run -p mini-skydive -- train --out runs/skydive` |
| battlegrounds/python（Python，经 HTTP 接 `archon serve --train`） | `agent/battlegrounds/python` |
| omni-rl（Qwen2.5-Omni 全模态 GRPO） | `cargo run -p omni-rl -- train --out runs/omni` |

## License

MIT
