#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case)]
#![allow(clippy::all, unnecessary_transmutes)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

pub const METALLIB_PATH: &str = match option_env!("ARCHON_MLX_METALLIB") {
    Some(p) => p,
    None => "",
};
