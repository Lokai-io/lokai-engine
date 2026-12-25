use lokai_quant_q3_q5_k::{decode_q3_k, decode_q5_k};
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let format = args
        .next()
        .ok_or("usage: k_quant_decode_probe q3_k|q5_k INPUT OUTPUT VALUE_COUNT")?
        .to_string_lossy()
        .to_ascii_lowercase();
    let input = PathBuf::from(args.next().ok_or("missing input path")?);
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
    let values = match format.as_str() {
        "q3_k" => decode_q3_k(&payload, value_count)?,
        "q5_k" => decode_q5_k(&payload, value_count)?,
        _ => return Err(format!("unsupported format: {format}").into()),
    };
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output, bytes)?;
    println!(
        "{{\"schema\":\"lokai.quant-q3-q5-k.decode-probe.v1\",\"format\":\"{}\",\"source_bytes\":{},\"output_values\":{}}}",
        format,
        payload.len(),
        value_count
    );
    Ok(())
}
