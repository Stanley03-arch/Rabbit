//! CLI: print Rabbit model header as key=value lines.
//!
//! ```bash
//! cargo run -p rabbit-header -- models/ref-v2.rabbit
//! ```

use rabbit_header::RabbitHeader;
use std::env;
use std::process;

fn main() {
    let mut args = env::args().skip(1);
    let path = match args.next() {
        Some(p) => p,
        None => {
            eprintln!("usage: rabbit-header <model.rabbit>");
            process::exit(2);
        }
    };

    match RabbitHeader::from_path(&path) {
        Ok(h) => {
            println!("path={path}");
            println!("name={}", h.name);
            println!("version={}", h.version);
            println!("n_layers={}", h.n_layers);
            println!("hidden_dim={}", h.hidden_dim);
            println!("vocab_size={}", h.vocab_size);
            println!("n_experts={}", h.n_experts);
            println!("experts_per_token={}", h.experts_per_token);
            println!("expert_dim={}", h.expert_dim);
            println!("dense_size={}", h.dense_size);
            println!("expert_size={}", h.expert_size);
            println!("total_experts_size={}", h.total_experts_size);
            println!("dense_quant={}", h.dense_quant);
            println!("expert_quant={}", h.expert_quant);
            println!("n_heads={}", h.n_heads);
            println!("n_kv_heads={}", h.n_kv_heads);
            println!("head_dim={}", h.head_dim);
            println!("n_shared_experts={}", h.n_shared_experts);
        }
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    }
}
