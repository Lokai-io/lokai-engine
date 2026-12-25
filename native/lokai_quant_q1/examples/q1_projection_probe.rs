use lokai_quant_q1::{project_host_q1_0, Q1_BLOCK_BYTES, Q1_BLOCK_VALUES};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut payload = [0u8; Q1_BLOCK_BYTES];
    payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    payload[2..].fill(0xff);
    let input = vec![1.0f32; Q1_BLOCK_VALUES];
    let output = project_host_q1_0(&payload, &input, 1, Q1_BLOCK_VALUES, 1)?;
    println!(
        "{{\"schema\":\"lokai.quant-q1.projection-probe.v1\",\"input_dim\":{Q1_BLOCK_VALUES},\"payload_bytes\":{Q1_BLOCK_BYTES},\"output\":{}}}",
        output[0]
    );
    Ok(())
}
