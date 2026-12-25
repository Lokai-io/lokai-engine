use lokai_model_qwen4_exp_core::{
    run_linear_attention_body_f32, LinearAttentionBodyWeights, LinearAttentionProjectionOutputs,
};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
fn read(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let b = fs::read(path)?;
    if b.len() % 4 != 0 {
        return Err("not F32-aligned".into());
    }
    Ok(b.chunks_exact(4)
        .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect())
}
fn write(path: &Path, v: &[f32]) -> Result<(), Box<dyn Error>> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes())
    }
    fs::write(path, b)?;
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = env::args_os().skip(1).collect();
    if a.len() != 10 {
        return Err(
            "usage: qwen38_linear_body_probe QKV Z BETA ALPHA CONV SSM_A DT NORM OUT_DIR TOKENS"
                .into(),
        );
    }
    let p: Vec<PathBuf> = a[..9].iter().map(PathBuf::from).collect();
    let tokens = a[9].to_string_lossy().parse::<usize>()?;
    fs::create_dir_all(&p[8])?;
    let projections = LinearAttentionProjectionOutputs {
        qkv: read(&p[0])?,
        z: read(&p[1])?,
        beta: read(&p[2])?,
        alpha: read(&p[3])?,
    };
    let conv = read(&p[4])?;
    let ssm_a = read(&p[5])?;
    let dt = read(&p[6])?;
    let norm = read(&p[7])?;
    let started = Instant::now();
    let o = run_linear_attention_body_f32(
        &projections,
        tokens,
        16,
        48,
        128,
        128,
        4,
        LinearAttentionBodyWeights {
            value_head_layout: lokai_model_qwen4_exp_core::LinearValueHeadLayout::GgufTiled,
            conv_f32: &conv,
            ssm_a_f32: &ssm_a,
            dt_bias_f32: &dt,
            norm_f32: &norm,
        },
        1e-6,
    )?;
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    for (name, v) in [
        ("convolved_qkv", o.convolved_qkv.as_slice()),
        ("beta", o.beta.as_slice()),
        ("log_decay", o.log_decay.as_slice()),
        ("recurrent", o.recurrent.as_slice()),
        ("gated_norm", o.gated_norm.as_slice()),
    ] {
        write(&p[8].join(format!("rust_{name}.f32.bin")), v)?
    }
    println!("{{\"schema\":\"lokai.qwen4-exp.linear-body-probe.v1\",\"tokens\":{},\"elapsed_ms\":{:.6}}}",tokens,elapsed);
    Ok(())
}
