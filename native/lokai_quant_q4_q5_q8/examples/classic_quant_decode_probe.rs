use lokai_quant_q4_q5_q8::{decode, ClassicQuantType};
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let format = args
        .next()
        .ok_or("usage: classic_quant_decode_probe q4_0|q5_0|q8_0 INPUT OUTPUT VALUE_COUNT")?
        .to_string_lossy()
        .to_ascii_lowercase();
    let quant_type = match format.as_str() {
        "q4_0" => ClassicQuantType::Q4_0,
        "q5_0" => ClassicQuantType::Q5_0,
        "q8_0" => ClassicQuantType::Q8_0,
        _ => return Err(format!("unsupported format: {format}").into()),
    };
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
    let values = decode(quant_type, &payload, value_count)?;
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output, bytes)?;
    println!("{{\"schema\":\"lokai.classic-quant.decode-probe.v1\",\"format\":\"{}\",\"source_bytes\":{},\"output_values\":{}}}", format, payload.len(), value_count);
    Ok(())
}
