use std::path::PathBuf;

use archon_core::{AttentionStore, DType, KvStore, SeqId, Tensor};
use archon_nn::{BlockAllocator, BlockHash, PagedConfig, PagedStore};
use archon_reference::Reference;
use serde_json::{Value, json};

const HEADS: usize = 1;
const HEAD_DIM: usize = 2;

fn vectors(module: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors").join(format!("{module}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("vector file is a JSON list of cases")
}

fn num(v: &Value, key: &str) -> u64 {
    v[key].as_u64().unwrap_or_else(|| panic!("{key} in {v}"))
}

fn key_hash(key: u64) -> BlockHash {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&key.to_le_bytes());
    BlockHash(bytes)
}

fn status<E>(r: Result<(), E>) -> Value {
    json!(if r.is_ok() { "ok" } else { "error" })
}

fn allocator_op(a: &mut BlockAllocator, op: &Value) -> Value {
    let block = || num(op, "block") as u32;
    match op["op"].as_str().expect("op name") {
        "alloc" => json!(a.alloc()),
        "retain" => status(a.retain(block())),
        "release" => status(a.release(block())),
        "register" => a.register(block(), key_hash(num(op, "key"))).map_or(json!("error"), |fresh| json!(fresh)),
        "unregister" => status(a.unregister(block())),
        "reset_cache" => {
            a.reset_cache();
            json!("ok")
        }
        "lookup" => json!(a.lookup(&key_hash(num(op, "key")))),
        other => panic!("unknown allocator op {other}"),
    }
}

fn allocator_state(a: &BlockAllocator, result: Value) -> Value {
    json!({
        "result": result,
        "free": a.num_free(),
        "evictable": a.num_evictable(),
        "cached": a.num_cached(),
        "refs": (0..a.num_blocks() as u32).map(|b| a.refs(b)).collect::<Vec<_>>(),
    })
}

#[test]
fn allocator_reproduces_every_spec_trace() {
    for case in vectors("kv") {
        let input = &case["input"];
        let mut a = BlockAllocator::new(num(input, "blocks") as usize);
        let got: Vec<Value> = input["ops"]
            .as_array()
            .expect("ops")
            .iter()
            .map(|op| {
                let result = allocator_op(&mut a, op);
                allocator_state(&a, result)
            })
            .collect();
        assert_eq!(Value::Array(got), case["output"], "allocator trace {input}");
    }
}

struct Store {
    paged: PagedStore<Reference>,
    issued: u32,
    forks: u64,
}

impl Store {
    fn new(block_size: usize, num_blocks: usize) -> Self {
        let cfg = PagedConfig {
            num_layers: 1,
            num_blocks,
            block_size,
            kv_heads: HEADS,
            head_dim: HEAD_DIM,
            dtype: DType::F32,
        };
        Self { paged: PagedStore::new(cfg).expect("paged store"), issued: 0, forks: 0 }
    }

    fn step(&mut self, batch: &[(SeqId, usize)], commit: bool) -> Value {
        if self.paged.begin(batch).is_err() {
            return json!("error");
        }
        if !commit {
            self.paged.abort();
            return json!("ok");
        }
        let rows: usize = batch.iter().map(|b| b.1).sum();
        let x = Tensor::<Reference>::zeros(&[rows, HEADS, HEAD_DIM], DType::F32).expect("rows");
        self.paged.attend(0, &x, &x, &x, 1.0).expect("attend the only layer");
        status(self.paged.commit())
    }

    fn fork(&mut self, src: SeqId, len: usize) -> Value {
        self.forks += 1;
        let hashes: Vec<BlockHash> =
            (0..len / self.paged.block_size()).map(|i| key_hash((self.forks << 32) | i as u64)).collect();
        if self.paged.cache_blocks(src, &hashes).is_err() {
            return json!("error");
        }
        let (id, shared) = self.paged.add_seq_cached(&hashes).expect("hashes of live blocks hit");
        assert_eq!(shared, len, "fork of {src:?} shares the requested prefix");
        self.paged.reset_prefix_cache();
        self.issued = id.0 + 1;
        json!(id.0)
    }

    fn apply(&mut self, op: &Value) -> Value {
        let seq = |key: &str| SeqId(num(op, key) as u32);
        match op["op"].as_str().expect("op name") {
            "add" => {
                let id = self.paged.add_seq();
                self.issued = id.0 + 1;
                json!(id.0)
            }
            "remove" => status(self.paged.remove_seq(seq("seq"))),
            "fork" => self.fork(seq("src"), num(op, "len") as usize),
            "step" => {
                let batch: Vec<(SeqId, usize)> = op["batch"]
                    .as_array()
                    .expect("batch")
                    .iter()
                    .map(|e| (SeqId(e[0].as_u64().expect("seq") as u32), e[1].as_u64().expect("rows") as usize))
                    .collect();
                self.step(&batch, op["commit"].as_bool().expect("commit"))
            }
            other => panic!("unknown store op {other}"),
        }
    }

    fn state(&self, result: Value) -> Value {
        let seqs: Vec<Value> = (0..self.issued)
            .map(SeqId)
            .filter_map(|s| {
                let blocks = self.paged.blocks(s).ok()?;
                Some(json!({ "seq": s.0, "len": self.paged.seq_len(s).ok()?, "blocks": blocks }))
            })
            .collect();
        let alloc = self.paged.allocator();
        json!({
            "result": result,
            "seqs": seqs,
            "available": alloc.num_free(),
            "refs": (0..alloc.num_blocks() as u32).map(|b| alloc.refs(b)).collect::<Vec<_>>(),
        })
    }
}

#[test]
fn paged_store_reproduces_every_spec_schedule() {
    for case in vectors("kv_store") {
        let input = &case["input"];
        let mut store = Store::new(num(input, "block_size") as usize, num(input, "blocks") as usize);
        let got: Vec<Value> = input["ops"]
            .as_array()
            .expect("ops")
            .iter()
            .map(|op| {
                let result = store.apply(op);
                store.state(result)
            })
            .collect();
        assert_eq!(Value::Array(got), case["output"], "store schedule {input}");
    }
}
