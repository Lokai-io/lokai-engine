use lokai_model_qwen4_exp_core::executor::{
    validate_text_tensor_inventory, Qwen4ExpTopology, TensorDescriptor,
};
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let path = env::args()
        .nth(1)
        .ok_or_else(|| "usage: qwen38_inventory_probe <name-tab-shape inventory>".to_owned())?;
    let text = if path == "-" {
        let mut text = String::new();
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("read stdin: {error}"))?;
        text
    } else {
        fs::read_to_string(&path).map_err(|error| format!("read {path}: {error}"))?
    };
    let mut names = Vec::new();
    let mut shapes = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (name, shape_text) = line
            .split_once('\t')
            .ok_or_else(|| format!("line {} has no tab separator", line_index + 1))?;
        let shape = if shape_text.is_empty() {
            Vec::new()
        } else {
            shape_text
                .split(',')
                .map(|value| {
                    value
                        .parse::<usize>()
                        .map_err(|error| format!("line {} shape: {error}", line_index + 1))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        names.push(name.to_owned());
        shapes.push(shape);
    }
    let descriptors = names
        .iter()
        .zip(&shapes)
        .map(|(name, shape)| TensorDescriptor {
            name,
            shape: shape.as_slice(),
        })
        .collect::<Vec<_>>();
    let receipt =
        validate_text_tensor_inventory(&Qwen4ExpTopology::qwen38_flash_next(), &descriptors)
            .map_err(|error| error.to_string())?;
    println!(
        "{{\"schema\":\"lokai.qwen4exp.tensor-inventory.v1\",\"passed\":true,\"expected_count\":{},\"observed_count\":{},\"linear_layers\":{},\"indexed_layers\":{},\"ple_layers\":{}}}",
        receipt.expected_count,
        receipt.observed_count,
        receipt.linear_layers,
        receipt.indexed_layers,
        receipt.ple_layers
    );
    Ok(())
}
