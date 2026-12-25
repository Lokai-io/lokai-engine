use lokai_tokenizer::encode_prompt_segments_json;
use serde_json::{json, Value};

pub fn prompt(tokenizer: &str, question: &str, resumed: bool) -> Result<Vec<u32>, String> {
    let prefix = if resumed {
        // The shared session lifecycle inserts the actual prior terminal token.
        "\n<|im_start|>user\n"
    } else {
        "<|im_start|>system\nYou are Qwen3 4B running locally in a Lokai text session. Answer in the user's language.<|im_end|>\n<|im_start|>user\n"
    };
    let segments = json!([
        {"text":prefix,"allow_special":true},
        {"text":question,"allow_special":false},
        {"text":"<|im_end|>\n<|im_start|>assistant\n","allow_special":true}
    ]);
    let encoded = encode_prompt_segments_json(tokenizer, &segments.to_string())?;
    let mut payload: Value = serde_json::from_str(&encoded).map_err(|e| e.to_string())?;
    let ids: Vec<u32> =
        serde_json::from_value(payload["prompt_ids"].take()).map_err(|e| e.to_string())?;
    if (!resumed && ids.first() != Some(&151644))
        || ids.iter().filter(|id| **id == 151644).count() != if resumed { 2 } else { 3 }
        || ids.iter().filter(|id| **id == 151645).count() != if resumed { 1 } else { 2 }
    {
        return Err("unexpected Qwen3 chat template".into());
    }
    Ok(ids)
}
