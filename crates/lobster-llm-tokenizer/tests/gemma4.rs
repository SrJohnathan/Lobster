//! BPE Gemma 4 usa Unicode direto, espaços escapados e bytes de fallback.

mod common;

use common::{VocabBuilder, write_temp};
use lobster_llm_gguf::GgufFile;
use lobster_llm_tokenizer::Tokenizer;

#[test]
fn gemma4_preserves_spaces_unicode_and_special_tokens() {
    let bytes = VocabBuilder::new()
        .meta_str("tokenizer.ggml.model", "gemma4")
        .meta_string_array(
            "tokenizer.ggml.tokens",
            &["<bos>", "a", "b", "ab", "▁", "\n", "é", "<0x21>"],
        )
        .meta_string_array("tokenizer.ggml.merges", &["a b"])
        .meta_i32_array("tokenizer.ggml.token_type", &[3, 1, 1, 1, 1, 1, 1, 6])
        .meta_u32("tokenizer.ggml.bos_token_id", 0)
        .build();
    let file = write_temp(&bytes);
    let tokenizer = Tokenizer::from_gguf(&GgufFile::open(file.path()).unwrap()).unwrap();
    let ids = tokenizer.encode("ab é\n!", true).unwrap();
    assert_eq!(ids, [0, 3, 4, 6, 5, 7]);
    assert_eq!(tokenizer.decode(&ids).unwrap(), "ab é\n!");
    assert_eq!(
        tokenizer.encode_with_special("<bos>ab", false).unwrap(),
        [0, 3]
    );
}
