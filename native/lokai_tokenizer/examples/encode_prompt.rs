use std::env;

fn main() -> Result<(), String> {
    let mut arguments = env::args().skip(1);
    let tokenizer_path = arguments
        .next()
        .ok_or_else(|| "usage: encode_prompt TOKENIZER_JSON PROMPT".to_string())?;
    let prompt = arguments
        .next()
        .ok_or_else(|| "usage: encode_prompt TOKENIZER_JSON (PROMPT | --file PATH | --stdin | --contract)".to_string())?;
    if prompt == "--contract" {
        if arguments.next().is_some() {
            return Err("unexpected argument after --contract".into());
        }
        println!("{}", lokai_tokenizer::runtime_contract_json(&tokenizer_path)?);
        return Ok(());
    }
    let prompt = if prompt == "--stdin" {
        std::io::read_to_string(std::io::stdin().lock()).map_err(|e| e.to_string())?
    } else if prompt == "--file" {
        let path = arguments.next().ok_or_else(|| "missing prompt file path".to_string())?;
        std::fs::read_to_string(&path).map_err(|error| format!("prompt_file_read:{path}:{error}"))?
    } else { prompt };
    if arguments.next().is_some() {
        return Err("usage: encode_prompt TOKENIZER_JSON PROMPT".to_string());
    }
    println!(
        "{}",
        lokai_tokenizer::encode_prompt_json(&tokenizer_path, &prompt)?
    );
    Ok(())
}
