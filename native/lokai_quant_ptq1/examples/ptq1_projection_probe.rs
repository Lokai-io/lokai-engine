use lokai_quant_ptq1::{project_ptq1_0_batch, PTQ1_0_BLOCK_BYTES, PTQ1_0_BLOCK_VALUES};

fn main() {
    let mut block = [0u8; PTQ1_0_BLOCK_BYTES];
    block[26..28].copy_from_slice(&0x3c00u16.to_le_bytes());
    let input = vec![1.0f32; PTQ1_0_BLOCK_VALUES];
    let output = project_ptq1_0_batch(&block, &input, 1, PTQ1_0_BLOCK_VALUES, 1)
        .expect("PTQ1_0 projection probe failed");
    println!("ptq1_projection={}", output[0]);
}
