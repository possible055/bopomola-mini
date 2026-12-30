/// Initial (21), medial (3), final (13) symbols in the layout's column order.
pub const SYMBOLS: &str = "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ";
pub const KEYS_STANDARD: &str = "1qaz2wsxedcrfv5tgbyhnujm8ik,9ol.0p;/-";
pub const KEYS_ETEN: &str = "bpmfdtnlvkhg7c,./j;'sexuaorwiqzy890-=";
/// Tone marks for tone 1..5 (tone 1 is unmarked).
pub const TONE_MARKS: [&str; 5] = ["", "ˊ", "ˇ", "ˋ", "˙"];
pub const TONE_KEYS_STANDARD: [char; 4] = ['6', '3', '4', '7'];
pub const TONE_KEYS_ETEN: [char; 4] = ['2', '3', '4', '1'];

/// Column of a symbol (0 initial, 1 medial, 2 final), `None` for any other character.
pub fn symbol_column(symbol: char) -> Option<usize> {
    let i = SYMBOLS.chars().position(|c| c == symbol)?;
    Some(if i < 21 {
        0
    } else if i < 24 {
        1
    } else {
        2
    })
}
