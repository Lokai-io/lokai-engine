use lokai_quant_q4_k::decode_q4_k;
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let input = PathBuf::from(
        args.next()
            .ok_or("usage: q4_k_decode_probe INPUT OUTPUT VALUE_COUNT")?,
    );
    let output = PathBuf::from(args.next().ok_or("missing output path")?);
    let value_count = args
        .next()
        .ok_or("missing value count")?
        .to_string_lossy()
        .parse::<usize>()?;
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let payload = fs::read(&input)?;
    let values = decode_q4_k(&payload, value_count)?;
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&output, bytes)?;
    println!(
        "{{\"schema\":\"lokai.quant-q4-k.decode-probe.v1\",\"source_bytes\":{},\"output_values\":{}}}",
        payload.len(),
        value_count
    );
    Ok(())
}
