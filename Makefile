CARGO ?= cargo
ARCHON := target/release/archon
ANTT := third_party/rattle/antt/target/release/antt
PYAGENT := agent/battlegrounds/python
MODEL ?= mlx-community/Qwen3-VL-4B-Instruct-4bit
PORT ?= 8000
PID ?= $(shell pgrep -n -f 'archon serve')
REPORT ?= bench/out/archon.json
BASELINE ?= $(wildcard bench/results/m0/*.json)
GATE ?=
EXTRA := '{"ignore_eos":true,"logit_bias":{"151645":-100,"151643":-100},"top_p":1.0,"top_k":0}'

.DEFAULT_GOAL := help
.PHONY: help setup build release test spec clippy fmt fmt-check rules formal parity parity-exact py-test check \
	probe serve serve-train bench gate gate-strict fixtures

help:
	@grep -E '^[a-z][a-z-]*:' Makefile | cut -d: -f1

setup:
	git submodule update --init --recursive
	tools/setup_antt.sh

build:
	$(CARGO) build --workspace

release:
	$(CARGO) build --release -p archon-cli -p mini-skydive -p omni-rl
	for b in archon mini-skydive omni-rl; do codesign -f -s - target/release/$$b; done

test:
	$(CARGO) test --workspace

spec:
	$(CARGO) test --workspace --test spec

clippy:
	$(CARGO) clippy --workspace --all-targets -- -D warnings

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

rules:
	python3 tools/check_rules.py

formal:
	$(ANTT) check formal/src
	python3 tools/formal/gen_vectors.py
	git diff --exit-code formal/vectors

parity: release
	$(ARCHON) parity --backend mlx

parity-exact: release
	$(ARCHON) parity --backend reference --suite engine

$(PYAGENT)/.venv:
	cd $(PYAGENT) && uv venv -p 3.13 .venv && uv pip install --python .venv/bin/python -e '.[dev]'

py-test: $(PYAGENT)/.venv
	cd $(PYAGENT) && .venv/bin/python -m pytest -q && .venv/bin/ruff check .

check: rules fmt-check clippy test formal parity parity-exact py-test

probe: release
	$(ARCHON) probe --gemm --bandwidth

serve: release
	$(ARCHON) serve --model $(MODEL) --port $(PORT)

serve-train: release
	$(ARCHON) serve --model $(MODEL) --port $(PORT) --train --out runs/agent --train-temperature 0.7

bench: release
	$(ARCHON) bench serve --url http://127.0.0.1:$(PORT) --model $(MODEL) $(if $(PID),--pid $(PID)) --extra $(EXTRA) \
		--out $(REPORT)

gate: release
	$(ARCHON) bench gate $(REPORT) --baseline $(BASELINE) $(GATE)

gate-strict:
	$(MAKE) gate GATE=--strict

fixtures:
	uv run tools/fixtures/gen_fixtures.py --out fixtures
