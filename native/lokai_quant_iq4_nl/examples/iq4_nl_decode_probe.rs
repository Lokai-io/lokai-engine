use lokai_quant_iq4_nl::decode_iq4_nl_rows;
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let input = PathBuf::from(
        args.next()
            .ok_or("usage: iq4_nl_decode_probe INPUT OUTPUT VALUE_COUNT")?,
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

    let payload = fs::read(input)?;
    let (values, receipt) = decode_iq4_nl_rows(&payload, 1, value_count)?;
    let mut bytes = Vec::with_capacity(receipt.output_bytes);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output, &bytes)?;

    println!(
        "{{\"schema\":\"lokai.quant-iq4-nl.decode-probe.v1\",\"rows\":{},\"values_per_row\":{},\"block_count\":{},\"source_bytes\":{},\"output_values\":{},\"output_bytes\":{}}}",
        receipt.rows,
        receipt.values_per_row,
        receipt.block_count,
        receipt.source_bytes,
        receipt.output_values,
        receipt.output_bytes,
    );
    Ok(())
}
