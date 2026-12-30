use std::sync::LazyLock;

/// libchewing-data `misc/symbols.dat` (LICENSES/data.md): a line is `category=symbols`, or one symbol alone.
pub(crate) static SYMBOLS: LazyLock<Vec<(&str, &str)>> = LazyLock::new(|| {
    include_str!("../../../data/lexicon/chewing-symbols.dat")
        .lines()
        .map(|line| line.split_once('=').unwrap_or((line, "")))
        .collect()
});
