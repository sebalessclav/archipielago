mod chat;
mod server;

use archipielago_core::{
    ArchipielagoEngine, GpuResidentEngine, LraState, NativeTrainer, SamplerConfig, Scratch,
    TrainConfig,
};
use archipielago_format::DwcCartridge;
use archipielago_hal::{discover_gpus, AnyBackend, ComputeBackend, CpuSimdBackend};
use archipielago_tok::{BpeTokenizer, BOS_ID, EOS_ID};
use std::env;
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn usage() {
    eprintln!("ARCHIPIELAGO v1.0.0 — Universal Edge AI Runtime & Native Trainer (CPU + GPU, Zero Python)");
    eprintln!();
    eprintln!("Quick Start:");
    eprintln!("  archipielago run <model.dwc>                    Interactive offline coding chat");
    eprintln!("  archipielago run <model.dwc> \"def fib(n):\"      Instant code completion");
    eprintln!("  archipielago run <model.dwc> \"...\" --gpu        Run 100% resident on GPU (NVIDIA/AMD/Intel)");
    eprintln!("  archipielago serve <model.dwc>                  Start local OpenAI API on http://127.0.0.1:8080");
    eprintln!("  archipielago train <base.dwc> --data <txt> --out <out.dwc>  On-device LoRA+AdamW training");
    eprintln!("  archipielago bench <model.dwc> [--gpu]          Benchmark speed on CPU or GPU");
    eprintln!("  archipielago devices                            List detected CPU & GPU hardware");
    eprintln!();
    eprintln!("Advanced:");
    eprintln!("  archipielago info <model.dwc>");
    eprintln!("  archipielago fim <model.dwc> --prefix <A> --suffix <B> [--gpu]");
    eprintln!("  Flags: --gpu | --device cpu|gpu|gpu:1 | --threads N | --max-new N | --temp F | --port N");
    eprintln!("  Train: --data <file> --out <file.dwc> --steps N --seq-len N --grad-accum N --rank N --lr F");
}

fn unescape(s: &str) -> String {
    s.replace("\\n", "\n").replace("\\t", "\t")
}

fn generate_ids<B: ComputeBackend>(
    engine: &ArchipielagoEngine<B>,
    prompt_ids: &[usize],
    max_new: usize,
    eos_id: usize,
    scfg: SamplerConfig,
) -> Result<(Vec<usize>, f64, f64), String> {
    let cfg = &engine.cart.header.config;
    let mut st = LraState::new(cfg);
    let mut sc = Scratch::new(cfg);
    let (out_ids, stats) =
        engine.generate_stream(prompt_ids, &mut st, &mut sc, max_new, eos_id, scfg, |_| true)?;
    Ok((out_ids, stats.prefill_ms, stats.decode_ms))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(1);
    }
    let cmd = args[1].as_str();

    if cmd == "devices" {
        let cpu = CpuSimdBackend::new(1);
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        println!("=== ARCHIPIELAGO v0.5 HARDWARE DISCOVERY ===");
        println!("  [CPU] {} | {} logical threads", cpu.name(), logical);
        let gpus = discover_gpus();
        if gpus.is_empty() {
            println!("  [GPU] None detected via OpenCL (CPU SIMD backend active)");
        } else {
            for g in &gpus {
                println!(
                    "  [GPU #{}] {} | Vendor: {} | {} CUs | {} MiB VRAM (OpenCL Vendor-Neutral)",
                    g.index, g.name, g.vendor, g.compute_units, g.vram_mib
                );
            }
        }
        return;
    }

    if args.len() < 3 {
        usage();
        std::process::exit(1);
    }

    let path = &args[2];
    let mut device = String::from("cpu");
    let mut threads: usize = 6;
    let mut tokens: usize = 200;
    let mut max_new: usize = 48;
    let mut port: u16 = 8080;
    let mut temperature: f32 = 0.0;
    let mut rep_penalty: f32 = 1.0;
    let mut top_k: usize = 40;
    let mut top_p: f32 = 0.95;
    let mut prompt_arg = String::new();
    let mut prefix_arg = String::new();
    let mut suffix_arg = String::new();
    let mut data_arg = String::new();
    let mut out_arg = String::new();
    let mut train_steps: usize = 50;
    let mut seq_len: usize = 128;
    let mut grad_accum: usize = 1;
    let mut lora_rank: usize = 16;
    let mut lr_max: f32 = 3.0e-4;
    let mut save_every: usize = 50;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" => { device = String::from("gpu"); i += 1; }
            "--cpu" => { device = String::from("cpu"); i += 1; }
            "--device" if i + 1 < args.len() => { device = args[i + 1].to_lowercase(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(6); i += 2; }
            "--tokens" if i + 1 < args.len() => { tokens = args[i + 1].parse().unwrap_or(200); i += 2; }
            "--max-new" if i + 1 < args.len() => { max_new = args[i + 1].parse().unwrap_or(48); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(8080); i += 2; }
            "--temp" if i + 1 < args.len() => { temperature = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--rep-penalty" if i + 1 < args.len() => { rep_penalty = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--top-k" if i + 1 < args.len() => { top_k = args[i + 1].parse().unwrap_or(40); i += 2; }
            "--top-p" if i + 1 < args.len() => { top_p = args[i + 1].parse().unwrap_or(0.95); i += 2; }
            "--prompt" if i + 1 < args.len() => { prompt_arg = unescape(&args[i + 1]); i += 2; }
            "--prefix" if i + 1 < args.len() => { prefix_arg = unescape(&args[i + 1]); i += 2; }
            "--suffix" if i + 1 < args.len() => { suffix_arg = unescape(&args[i + 1]); i += 2; }
            "--data" if i + 1 < args.len() => { data_arg = args[i + 1].clone(); i += 2; }
            "--out" if i + 1 < args.len() => { out_arg = args[i + 1].clone(); i += 2; }
            "--steps" if i + 1 < args.len() => { train_steps = args[i + 1].parse().unwrap_or(50); i += 2; }
            "--seq-len" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap_or(128); i += 2; }
            "--grad-accum" if i + 1 < args.len() => { grad_accum = args[i + 1].parse().unwrap_or(1).max(1); i += 2; }
            "--rank" if i + 1 < args.len() => { lora_rank = args[i + 1].parse().unwrap_or(16); i += 2; }
            "--lr" if i + 1 < args.len() => { lr_max = args[i + 1].parse().unwrap_or(3.0e-4); i += 2; }
            "--save-every" if i + 1 < args.len() => { save_every = args[i + 1].parse().unwrap_or(50).max(1); i += 2; }
            other => {
                // Positional prompt for `archipielago run model.dwc "def fib(n):"`
                if !other.starts_with("--") && prompt_arg.is_empty() {
                    prompt_arg = unescape(other);
                }
                i += 1;
            }
        }
    }

    // Friendly alias: `run <model>` -> interactive `repl`; `run <model> "prompt"` -> `complete`
    let cmd = if cmd == "run" {
        if prompt_arg.is_empty() { "repl" } else { "complete" }
    } else {
        cmd
    };

    let sampler_cfg = SamplerConfig {
        temperature,
        top_k,
        top_p,
        rep_penalty,
        seed: 42,
    };

    let t_open = Instant::now();
    let cart = DwcCartridge::open(path).unwrap_or_else(|e| {
        eprintln!("Error loading cartridge: {e}");
        std::process::exit(1);
    });
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let backing_str = if cart.is_mmap() {
        "Zero-Copy OS mmap"
    } else {
        "Aligned Heap"
    };

    // Full-GPU Resident OpenCL path when --device gpu or --device gpu:N
    if device == "gpu" || device.starts_with("gpu:") {
        let gpu_idx: usize = device
            .strip_prefix("gpu:")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let t_gpu = Instant::now();
        let gpu = GpuResidentEngine::new(&cart, gpu_idx).unwrap_or_else(|e| {
            eprintln!("Full-GPU Resident init error: {e}");
            std::process::exit(1);
        });
        let gpu_init_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
        let state_mib = LraState::new(&cart.header.config).state_bytes() as f64 / (1024.0 * 1024.0);

        match cmd {
            "bench" => {
                for k in 0..10 {
                    gpu.step_token_argmax(42 + k, true);
                }
                let t0 = Instant::now();
                let mut last_top = 0usize;
                for k in 0..tokens {
                    last_top = gpu.step_token_argmax(42 + (k % 20), true);
                }
                let dt = t0.elapsed().as_secs_f64();
                let tps = (tokens as f64) / dt;
                let ms_tok = (dt * 1000.0) / (tokens as f64);

                // Prefill T=128 (async queued in VRAM, 1 sync at end)
                gpu.reset_state();
                let prefill_len = 128usize;
                let t_pre = Instant::now();
                for k in 0..prefill_len {
                    let is_last = k + 1 == prefill_len;
                    let _ = gpu.step_token_argmax(42 + (k % 20), is_last);
                }
                let dt_pre = t_pre.elapsed().as_secs_f64();
                let pre_tps = (prefill_len as f64) / dt_pre;

                println!("=== ARCHIPIELAGO v1.0.0 FULL-GPU RESIDENT BENCHMARK ===");
                println!(
                    "  Cartridge  : {} ({:.2} MiB, {}, {backing_str})",
                    cart.header.abi,
                    cart.file_size() as f64 / (1024.0 * 1024.0),
                    cart.quant_name()
                );
                println!("  GPU Device : #{} {} ({} MiB VRAM, OpenCL 100% Resident)", gpu_idx, gpu.device_name, gpu.vram_mib);
                println!("  Cold Load  : {:.2} ms (mmap) + {:.1} ms (JIT + VRAM upload)", open_ms, gpu_init_ms);
                println!("  O(1) State : {:.3} MiB (100% resident in VRAM, 0 PCIe/layer)", state_mib);
                println!("  Prefill 128: {:.1} tok/s ({:.2} ms total)", pre_tps, dt_pre * 1000.0);
                println!("  Decode T=1 : {:.1} tok/s ({:.2} ms/tok) over {} tokens [top={}]", tps, ms_tok, tokens, last_top);
                return;
            }
            "complete" => {
                let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
                let is_gqa = cart.header.config.layer_types.contains(&3);
                let eos_id = tok
                    .special_id("<|im_end|>")
                    .or_else(|| tok.special_id("<|endoftext|>"))
                    .unwrap_or(EOS_ID);
                let mut pids = if is_gqa { Vec::new() } else { vec![BOS_ID] };
                pids.extend(tok.encode(&prompt_arg));
                print!("{prompt_arg}");
                let mut stdout = io::stdout();
                let _ = stdout.flush();
                let t_pre = Instant::now();
                let mut cur = 0usize;
                for (idx, &tid) in pids.iter().enumerate() {
                    cur = gpu.step_token_argmax(tid, idx + 1 == pids.len());
                }
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut out_ids = Vec::with_capacity(max_new);
                if cur != eos_id {
                    out_ids.push(cur);
                    print!("{}", tok.decode(&[cur]));
                    let _ = stdout.flush();
                    for _ in 1..max_new {
                        cur = gpu.step_token_argmax(cur, true);
                        if cur == eos_id { break; }
                        out_ids.push(cur);
                        print!("{}", tok.decode(&[cur]));
                        let _ = stdout.flush();
                    }
                }
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                println!();
                let tps = if dec_ms > 0.01 { (out_ids.len() as f64) / (dec_ms / 1000.0) } else { 0.0 };
                eprintln!(
                    "[ARCHIPIELAGO v0.7 FULL-GPU COMPLETE | {} | prefill={:.1}ms ({} tok) | decode={:.1}ms ({} tok @ {:.1} tok/s)]",
                    gpu.device_name, pre_ms, pids.len(), dec_ms, out_ids.len(), tps
                );
                return;
            }
            "fim" => {
                let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
                let fim_pre = tok.special_id("<fim_prefix>").unwrap_or(18);
                let fim_suf = tok.special_id("<fim_suffix>").unwrap_or(19);
                let fim_mid = tok.special_id("<fim_middle>").unwrap_or(20);
                let mut pids = vec![BOS_ID, fim_pre];
                pids.extend(tok.encode(&prefix_arg));
                pids.push(fim_suf);
                pids.extend(tok.encode(&suffix_arg));
                pids.push(fim_mid);
                let t_pre = Instant::now();
                let mut cur = 0usize;
                for (idx, &tid) in pids.iter().enumerate() {
                    cur = gpu.step_token_argmax(tid, idx + 1 == pids.len());
                }
                let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut out_ids = Vec::with_capacity(max_new);
                if cur != EOS_ID {
                    out_ids.push(cur);
                    for _ in 1..max_new {
                        cur = gpu.step_token_argmax(cur, true);
                        if cur == EOS_ID { break; }
                        out_ids.push(cur);
                    }
                }
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let tps = if dec_ms > 0.01 { (out_ids.len() as f64) / (dec_ms / 1000.0) } else { 0.0 };
                println!(
                    "[ARCHIPIELAGO v0.7 FULL-GPU FIM | {} | prefill={:.1}ms ({} tok) | decode={:.1}ms ({} tok @ {:.1} tok/s)]",
                    gpu.device_name, pre_ms, pids.len(), dec_ms, out_ids.len(), tps
                );
                println!("--- INFILLED ---");
                println!("{}", tok.decode(&out_ids));
                return;
            }
            "serve" => {
                let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
                if let Err(e) = server::run_server_gpu(&gpu, &tok, port, open_ms) {
                    eprintln!("GPU Server error: {e}");
                    std::process::exit(1);
                }
                return;
            }
            _ => {}
        }
    }

    let backend = AnyBackend::select(&device, threads).unwrap_or_else(|e| {
        eprintln!("Backend init error: {e}");
        std::process::exit(1);
    });
    let backend_name = backend.name();
    let active_threads = backend.threads();
    let engine = ArchipielagoEngine::new(&cart, backend).unwrap_or_else(|e| {
        eprintln!("Engine init error: {e}");
        std::process::exit(1);
    });
    let cfg = &cart.header.config;

    match cmd {
        "info" => {
            let state = LraState::new(cfg);
            let t_tok = Instant::now();
            let has_tok = cart
                .tokenizer_bytes()
                .and_then(BpeTokenizer::from_tok1_bytes)
                .is_ok();
            let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
            println!("=== ARCHIPIELAGO v0.5 CARTRIDGE INFO ===");
            println!(
                "  File       : {path} ({:.2} MiB, {backing_str})",
                cart.file_size() as f64 / (1024.0 * 1024.0)
            );
            println!("  ABI        : {} (step {})", cart.header.abi, cart.header.step);
            println!("  Quant      : {}", cart.quant_name());
            println!(
                "  Arch       : {} layers, d={}, vocab={}, pos={}",
                cfg.n_layers,
                cfg.d_model,
                cfg.vocab_size,
                if cfg.pos_mode == 0 { "rel_rope" } else { "nope" }
            );
            println!("  Backend    : {} ({} threads)", backend_name, active_threads);
            println!(
                "  Tokenizer  : {} ({:.2} ms load)",
                if has_tok { "Embedded TOK1 Native BPE" } else { "None" },
                tok_ms
            );
            println!(
                "  O(1) State : {:.3} MiB (cloneable snapshot + zeroize-on-drop)",
                state.state_bytes() as f64 / (1024.0 * 1024.0)
            );
            println!("  Cold Load  : {:.2} ms", open_ms);
        }
        "bench" => {
            let mut state = LraState::new(cfg);
            let mut scratch = Scratch::new(cfg);
            for k in 0..10 {
                engine.step_token(42 + k, &mut state, &mut scratch, true).unwrap();
            }
            let t0 = Instant::now();
            let mut last_top = 0usize;
            for k in 0..tokens {
                engine
                    .step_token(42 + (k % 20), &mut state, &mut scratch, true)
                    .unwrap();
                last_top = scratch
                    .logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
            }
            let dt = t0.elapsed().as_secs_f64();
            let tps = (tokens as f64) / dt;
            let ms_tok = (dt * 1000.0) / (tokens as f64);

            // Batched GEMM Prefill benchmark (T=128, warmed mmap/VRAM cache)
            let prefill_len = 128usize;
            let prefill_ids: Vec<usize> = (0..prefill_len).map(|k| 42 + (k % 20)).collect();
            let mut st_pre = LraState::new(cfg);
            engine
                .prefill_tokens(&prefill_ids[..32], &mut st_pre, &mut scratch, false)
                .unwrap();
            st_pre.reset();
            let t_pre = Instant::now();
            engine
                .prefill_tokens(&prefill_ids, &mut st_pre, &mut scratch, true)
                .unwrap();
            let dt_pre = t_pre.elapsed().as_secs_f64();
            let pre_tps = (prefill_len as f64) / dt_pre;

            println!("=== ARCHIPIELAGO v1.0.0 NATIVE BENCHMARK ===");
            println!(
                "  Cartridge  : {} ({:.2} MiB, {}, {backing_str})",
                cart.header.abi,
                cart.file_size() as f64 / (1024.0 * 1024.0),
                cart.quant_name()
            );
            println!("  Backend    : {} ({} threads)", backend_name, active_threads);
            println!("  Cold Load  : {:.2} ms", open_ms);
            println!(
                "  O(1) State : {:.3} MiB",
                state.state_bytes() as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Prefill 128: {:.1} tok/s ({:.2} ms total)",
                pre_tps,
                dt_pre * 1000.0
            );
            println!(
                "  Decode T=1 : {:.1} tok/s ({:.2} ms/tok) over {} tokens [top={}]",
                tps, ms_tok, tokens, last_top
            );
        }
        "complete" => {
            let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
            let is_gqa = cfg.layer_types.contains(&3);
            let eos_id = tok
                .special_id("<|im_end|>")
                .or_else(|| tok.special_id("<|endoftext|>"))
                .unwrap_or(EOS_ID);
            let mut pids = if is_gqa { Vec::new() } else { vec![BOS_ID] };
            pids.extend(tok.encode(&prompt_arg));
            let mut st = LraState::new(cfg);
            let mut sc = Scratch::new(cfg);
            print!("{prompt_arg}");
            let mut stdout = io::stdout();
            let _ = stdout.flush();
            let (out_ids, stats) = engine
                .generate_stream(&pids, &mut st, &mut sc, max_new, eos_id, sampler_cfg, |tid| {
                    print!("{}", tok.decode(&[tid]));
                    let _ = stdout.flush();
                    true
                })
                .unwrap();
            println!();
            let tps = if stats.decode_ms > 0.01 {
                (out_ids.len() as f64) / (stats.decode_ms / 1000.0)
            } else {
                0.0
            };
            eprintln!(
                "[ARCHIPIELAGO v0.5 COMPLETE | {} | load={:.2}ms ({backing_str}) | prefill={:.1}ms ({} tok) | decode={:.1}ms ({} tok @ {:.1} tok/s)]",
                backend_name, open_ms, stats.prefill_ms, pids.len(), stats.decode_ms, out_ids.len(), tps
            );
        }
        "fim" => {
            let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
            let fim_pre = tok.special_id("<fim_prefix>").unwrap_or(18);
            let fim_suf = tok.special_id("<fim_suffix>").unwrap_or(19);
            let fim_mid = tok.special_id("<fim_middle>").unwrap_or(20);
            let mut pids = vec![BOS_ID, fim_pre];
            pids.extend(tok.encode(&prefix_arg));
            pids.push(fim_suf);
            pids.extend(tok.encode(&suffix_arg));
            pids.push(fim_mid);
            let (out_ids, pre_ms, dec_ms) =
                generate_ids(&engine, &pids, max_new, EOS_ID, sampler_cfg).unwrap();
            let tps = if dec_ms > 0.01 {
                (out_ids.len() as f64) / (dec_ms / 1000.0)
            } else {
                0.0
            };
            let txt = tok.decode(&out_ids);
            println!(
                "[ARCHIPIELAGO v0.5 FIM | {} | load={:.2}ms ({backing_str}) | prefill={:.1}ms ({} tok) | decode={:.1}ms ({} tok @ {:.1} tok/s)]",
                backend_name, open_ms, pre_ms, pids.len(), dec_ms, out_ids.len(), tps
            );
            println!("--- INFILLED ---");
            println!("{txt}");
        }
        "repl" => {
            let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
            println!("=== ARCHIPIELAGO v0.5 OFFLINE STREAMING REPL ===");
            println!(
                "  Model: {} ({}, {backing_str}) | Backend: {} ({}T) | Load: {:.2} ms",
                cart.header.abi,
                cart.quant_name(),
                backend_name,
                active_threads,
                open_ms
            );
            println!("  Commands: type a code prompt (use \\n for newlines), :quit to exit.");
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            let mut st = LraState::new(cfg);
            let mut sc = Scratch::new(cfg);
            loop {
                print!("\narchipielago> ");
                let _ = stdout.flush();
                let mut line = String::new();
                match stdin.lock().read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(_) => break,
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == ":quit" || trimmed == ":exit" {
                    break;
                }
                st.reset();
                let prompt = unescape(trimmed);
                let mut pids = vec![BOS_ID];
                pids.extend(tok.encode(&prompt));
                print!("{prompt}");
                let _ = stdout.flush();
                let (out_ids, stats) = engine
                    .generate_stream(&pids, &mut st, &mut sc, max_new, EOS_ID, sampler_cfg, |tid| {
                        print!("{}", tok.decode(&[tid]));
                        let _ = stdout.flush();
                        true
                    })
                    .unwrap();
                println!();
                let tps = if stats.decode_ms > 0.01 {
                    (out_ids.len() as f64) / (stats.decode_ms / 1000.0)
                } else {
                    0.0
                };
                eprintln!(
                    "[prefill={:.1}ms ({} tok) | decode={:.1}ms ({} tok @ {:.1} tok/s)]",
                    stats.prefill_ms,
                    pids.len(),
                    stats.decode_ms,
                    out_ids.len(),
                    tps
                );
            }
        }
        "serve" => {
            let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
            if let Err(e) = server::run_server(&engine, &tok, port, open_ms) {
                eprintln!("Server error: {e}");
                std::process::exit(1);
            }
        }
        "train" => {
            if data_arg.is_empty() {
                eprintln!("Error: --data <corpus.txt> is required for `archipielago train`.");
                std::process::exit(1);
            }
            let out_path = if out_arg.is_empty() {
                format!("{path}.trained.dwc")
            } else {
                out_arg.clone()
            };
            let raw_text = std::fs::read_to_string(&data_arg).unwrap_or_else(|e| {
                eprintln!("Error reading --data '{data_arg}': {e}");
                std::process::exit(1);
            });
            let tok = BpeTokenizer::from_tok1_bytes(cart.tokenizer_bytes().unwrap()).unwrap();
            let mut corpus_ids: Vec<usize> = Vec::new();
            for chunk_txt in raw_text.split("\n\n") {
                let s = chunk_txt.trim();
                if s.is_empty() {
                    continue;
                }
                corpus_ids.push(BOS_ID);
                corpus_ids.extend(tok.encode(s));
                corpus_ids.push(EOS_ID);
            }
            if corpus_ids.len() < 4 {
                eprintln!("Error: dataset tokenized to fewer than 4 tokens.");
                std::process::exit(1);
            }
            let eff_seq = seq_len.min(corpus_ids.len() - 1).max(2);
            let tcfg = TrainConfig {
                rank: lora_rank,
                alpha: (lora_rank as f32) * 2.0,
                lr_max,
                lr_min: (lr_max * 0.05).max(1e-6),
                weight_decay: 0.01,
                grad_clip: 1.0,
                warmup_steps: (train_steps / 10).max(1).min(20),
                total_steps: train_steps,
                seed: 42,
            };
            let mut trainer = NativeTrainer::new(&engine, tcfg).unwrap_or_else(|e| {
                eprintln!("Trainer init error: {e}");
                std::process::exit(1);
            });
            println!("=== ARCHIPIELAGO v1.0.0 NATIVE ON-DEVICE TRAINER (ZERO PYTHON / ZERO CUDA) ===");
            println!(
                "  Base       : {} ({:.2} MiB, {}, {backing_str}, {:.2} ms load)",
                cart.header.abi,
                cart.file_size() as f64 / (1024.0 * 1024.0),
                cart.quant_name(),
                open_ms
            );
            println!("  Backend    : {} ({} threads, AVX2+FMA SIMD Backward)", backend_name, active_threads);
            println!(
                "  Adapters   : LoRA rank={} + Norms | {:.2}M trainable params ({:.1} MiB RAM w/ AdamW)",
                lora_rank,
                trainer.trainable_params() as f64 / 1e6,
                trainer.adapter_ram_bytes() as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Dataset    : {} ({} tokens) | steps={} | seq_len={} | grad_accum={} | lr={:.1e}",
                data_arg,
                corpus_ids.len(),
                train_steps,
                eff_seq,
                grad_accum,
                lr_max
            );
            let init_loss = trainer
                .eval_loss(&corpus_ids[..eff_seq], &corpus_ids[1..eff_seq + 1])
                .unwrap();
            println!(
                "  Init Eval  : loss={:.4} | ppl={:.2}",
                init_loss,
                init_loss.min(20.0).exp()
            );

            let max_start = corpus_ids.len() - eff_seq - 1;
            let mut cursor = 0usize;
            let t_all = Instant::now();
            for s in 1..=train_steps {
                let mut batch: Vec<(&[usize], &[usize])> = Vec::with_capacity(grad_accum);
                for _ in 0..grad_accum {
                    let st_idx = if max_start == 0 { 0 } else { cursor % (max_start + 1) };
                    cursor = cursor.wrapping_add(eff_seq);
                    batch.push((
                        &corpus_ids[st_idx..st_idx + eff_seq],
                        &corpus_ids[st_idx + 1..st_idx + eff_seq + 1],
                    ));
                }
                let stats = trainer.train_step_batch(&batch).unwrap_or_else(|e| {
                    eprintln!("Train step error: {e}");
                    std::process::exit(1);
                });
                if s == 1 || s % 5 == 0 || s == train_steps {
                    println!(
                        "  [step {:>4}/{}] loss={:.4} | ppl={:>6.2} | lr={:.2e} | gnorm={:.2} | {:.1} tok/s ({:.0} ms)",
                        stats.step,
                        train_steps,
                        stats.loss,
                        stats.ppl,
                        stats.lr,
                        stats.grad_norm,
                        stats.tok_s,
                        stats.step_ms
                    );
                }
                if s % save_every == 0 && s < train_steps {
                    trainer.save_merged_dwc(&out_path, None).unwrap();
                    println!("  [CHECKPOINT] Merged & saved standalone DWC1 -> {out_path}");
                }
            }
            let final_loss = trainer
                .eval_loss(&corpus_ids[..eff_seq], &corpus_ids[1..eff_seq + 1])
                .unwrap();
            let t_save = Instant::now();
            trainer.save_merged_dwc(&out_path, None).unwrap_or_else(|e| {
                eprintln!("Error saving merged DWC1: {e}");
                std::process::exit(1);
            });
            println!(
                "=== DONE in {:.2}s | Eval loss: {:.4} -> {:.4} (ppl {:.2} -> {:.2}) | Saved {} ({:.1} ms) ===",
                t_all.elapsed().as_secs_f64(),
                init_loss,
                final_loss,
                init_loss.min(20.0).exp(),
                final_loss.min(20.0).exp(),
                out_path,
                t_save.elapsed().as_secs_f64() * 1000.0
            );
        }
        "stream-gen" => {
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            for line in stdin.lock().lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => break,
                };
                let parts: Vec<&str> = line.trim().split_whitespace().collect();
                if parts.len() < 3 {
                    continue;
                }
                let mn: usize = parts[0].parse().unwrap_or(64);
                let eos: usize = parts[1].parse().unwrap_or(EOS_ID);
                let pids: Vec<usize> = parts[2]
                    .split(',')
                    .filter_map(|s| s.parse::<usize>().ok())
                    .collect();
                let (out_ids, pre_ms, dec_ms) =
                    generate_ids(&engine, &pids, mn, eos, SamplerConfig::default()).unwrap();
                let tps = if dec_ms > 0.01 {
                    (out_ids.len() as f64) / (dec_ms / 1000.0)
                } else {
                    0.0
                };
                let out_str: Vec<String> = out_ids.iter().map(|id| id.to_string()).collect();
                println!("{}|{:.2}|{:.2}|{:.1}", out_str.join(","), pre_ms, dec_ms, tps);
                let _ = stdout.flush();
            }
        }
        _ => {
            usage();
            std::process::exit(1);
        }
    }
}
