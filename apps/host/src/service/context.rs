use bopomola_config::SimplifiedContextMode;
use bopomola_engine::learn::is_han;
use std::collections::HashMap;

// Reviewed OpenCC 1.4.2 collisions: (alternate spelling, sole ST spelling).
const VARIANTS: &[(char, char)] = &[
    ('厠', '廁'),
    ('啟', '啓'),
    ('墻', '牆'),
    ('奬', '獎'),
    ('媯', '嬀'),
    ('溈', '潙'),
    ('畵', '畫'),
    ('竪', '豎'),
    ('絶', '絕'),
    ('綉', '繡'),
    ('綫', '線'),
    ('蒍', '蔿'),
    ('舘', '館'),
    ('眾', '衆'),
    ('説', '說'),
    ('謡', '謠'),
    ('鈎', '鉤'),
    ('鋭', '銳'),
    ('鎭', '鎮'),
    ('鷄', '雞'),
];

pub(crate) fn context_map(
    mode: SimplifiedContextMode,
    characters: &HashMap<char, char>,
    reverse: &HashMap<char, char>,
    knows: impl Fn(char) -> bool,
) -> HashMap<char, char> {
    if mode == SimplifiedContextMode::Off {
        return HashMap::new();
    }
    let mut sources = HashMap::new();
    for (&traditional, &simplified) in characters {
        if mode == SimplifiedContextMode::Variants
            && reverse.get(&simplified).is_some_and(|&canonical| VARIANTS.contains(&(traditional, canonical)))
        {
            continue;
        }
        sources.entry(simplified).and_modify(|source| *source = None).or_insert(Some(traditional));
    }
    sources
        .into_iter()
        .filter_map(|(simplified, source)| {
            let traditional = source?;
            (is_han(simplified)
                && is_han(traditional)
                && (mode == SimplifiedContextMode::Unique || reverse.get(&simplified) == Some(&traditional))
                && !knows(simplified)
                && knows(traditional))
            .then_some((simplified, traditional))
        })
        .collect()
}
