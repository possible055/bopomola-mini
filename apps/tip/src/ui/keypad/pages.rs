use std::sync::LazyLock;

/// The character keys of the board, top row first. A slot of a page is one of them, in this order.
/// `` ` `` is left out: it pins the keypad.
pub const ROWS: [&str; 4] = ["1234567890-=", "QWERTYUIOP[]\\", "ASDFGHJKL;'", "ZXCVBNM,./"];
pub const SLOTS: usize = 46;

pub type Page = [Option<char>; SLOTS];

pub struct Tab {
    pub name: &'static str,
    pub pages: Vec<Page>,
}

enum Fill {
    /// One page, one string per row of `ROWS`; a space leaves the key empty.
    Board([&'static str; 4]),
    /// The symbols of these categories of the file in file order, over as many pages as they need.
    Seq(&'static [&'static str]),
}

/// libchewing-data `misc/symbols.dat` (LICENSES/data.md): a line is `category=symbols`, or one symbol alone.
const SYMBOLS: &str = include_str!("../../../../../data/lexicon/chewing-symbols.dat");
/// The category whose symbols the first tab has, with those that have no category.
const COMMON: &str = "常用符號";

const TABS: [(&str, &[Fill]); 12] = [
    // By the mark on the key cap where there is one: `1` ！, `,` ，, `/` ？, `[` 「.
    (
        "常用",
        &[Fill::Board(["！＠＃＄％⋯＆＊（）—～", "‘’“”〝〞‵′〃※「」、", "《》〈〉【】『』·；：", "．×‧‥˙﹐﹒，。？"])],
    ),
    // The vertical form is one row below the horizontal one, on the key with the same number in its row.
    (
        "括號",
        &[Fill::Board(["（）「」『』〔〕【】《》", "︵︶﹁﹂﹃﹄︹︺︻︼︽︾", "〈〉｛｝﹙﹚﹛﹜﹝﹞", "︿﹀︷︸"])],
    ),
    // Greek letters by sound or shape, as on a Greek keyboard: `A` α, `P` π; `W` stays empty and `V` is ω.
    (
        "數學",
        &[
            Fill::Seq(&["數學符號"]),
            Fill::Board(["", "  ερτυθιοπ", "ασδφγηξκλ", "ζχψωβνμ"]),
            Fill::Board(["", "  ΕΡΤΥΘΙΟΠ", "ΑΣΔΦΓΗΞΚΛ", "ΖΧΨΩΒΝΜ"]),
        ],
    ),
    ("圖形", &[Fill::Seq(&["特殊圖形", "Unicode"])]),
    ("框線", &[Fill::Seq(&["單線框", "雙線框"]), Fill::Seq(&["線段"]), Fill::Seq(&["填色方塊"])]),
    ("表情", &[Fill::Seq(&["表情與情緒"])]),
    ("人物", &[Fill::Seq(&["人物與身體"])]),
    ("自然", &[Fill::Seq(&["動物、大自然", "天象與天氣"])]),
    ("飲食", &[Fill::Seq(&["飲食"])]),
    ("活動", &[Fill::Seq(&["節慶與活動", "時間"])]),
    ("物品", &[Fill::Seq(&["物品"])]),
    ("標誌", &[Fill::Seq(&["符號與標示"])]),
];

pub static KEYPAD: LazyLock<Vec<Tab>> =
    LazyLock::new(|| TABS.iter().map(|&(name, fills)| Tab { name, pages: pages(fills) }).collect());

fn file() -> impl Iterator<Item = (&'static str, &'static str)> {
    SYMBOLS.lines().map(|line| line.split_once('=').unwrap_or(("", line)))
}

fn pages(fills: &[Fill]) -> Vec<Page> {
    let common: String = file().filter(|(name, _)| matches!(*name, "" | COMMON)).map(|(_, symbols)| symbols).collect();
    let mut listed = Vec::new();
    let mut pages = Vec::new();
    for fill in fills {
        match fill {
            Fill::Board(rows) => {
                let mut page = [None; SLOTS];
                let mut first = 0;
                for (keys, marks) in ROWS.iter().zip(rows) {
                    for (slot, mark) in page[first..first + keys.len()].iter_mut().zip(marks.chars()) {
                        *slot = (mark != ' ').then_some(mark);
                    }
                    first += keys.len();
                }
                pages.push(page);
            }
            Fill::Seq(names) => {
                let from = listed.len();
                for symbol in
                    names.iter().flat_map(|n| file().filter(move |(name, _)| name == n)).flat_map(|(_, s)| s.chars())
                {
                    if !common.contains(symbol) && !listed.contains(&symbol) {
                        listed.push(symbol);
                    }
                }
                pages.extend(listed[from..].chunks(SLOTS).map(|chunk| std::array::from_fn(|i| chunk.get(i).copied())));
            }
        }
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_symbol_of_the_file_is_on_a_page_and_may_be_sent() {
        let file: BTreeSet<char> = file().flat_map(|(_, symbols)| symbols.chars()).collect();
        let shown: BTreeSet<char> = KEYPAD.iter().flat_map(|t| &t.pages).flatten().flatten().copied().collect();
        assert_eq!(shown, file);
        assert!(shown.into_iter().all(bopomola_protocol::visible_char));
    }
}
