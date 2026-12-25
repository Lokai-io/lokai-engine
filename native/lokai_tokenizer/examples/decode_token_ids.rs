use std::env;

fn main() -> Result<(), String> {
    let mut arguments = env::args().skip(1);
    let tokenizer_path = arguments
        .next()
        .ok_or_else(|| "usage: decode_token_ids TOKENIZER_JSON (TOKEN_IDS_JSON | --stdin)".to_string())?;
    let token_ids_json = arguments
        .next()
        .ok_or_else(|| "usage: decode_token_ids TOKENIZER_JSON (TOKEN_IDS_JSON | --stdin)".to_string())?;
    let token_ids_json = if token_ids_json == "--stdin" {
        std::io::read_to_string(std::io::stdin().lock()).map_err(|e| e.to_string())?
    } else {
        token_ids_json
    };
    if arguments.next().is_some() {
        return Err("usage: decode_token_ids TOKENIZER_JSON (TOKEN_IDS_JSON | --stdin)".to_string());
    }
    println!(
        "{}",
        lokai_tokenizer::decode_token_ids_json(&tokenizer_path, &token_ids_json)?
    );
    Ok(())
}
