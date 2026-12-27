use crate::context::context_map;
use crate::simplified::{SimplifiedConverter, load_st_characters};
use bopomola_config::SimplifiedContextMode;
use std::path::Path;

#[test]
fn only_reviewed_collisions_with_a_unique_reverse_mapping_are_merged() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let tables = SimplifiedConverter::load_from_install_dir(&root).ok().expect("OpenCC tables");
    let reverse = load_st_characters(&root).ok().expect("ST table");
    let knows = |c| "館說眾衆發髮後裡寧錘".contains(c);
    let mut characters = tables.characters();
    let variants = context_map(SimplifiedContextMode::Variants, &characters, &reverse, knows);
    assert_eq!(variants.get(&'馆'), Some(&'館'));
    assert_eq!(variants.get(&'说'), Some(&'說'));
    assert_eq!(variants.get(&'众'), Some(&'衆'));
    for c in "发后里宁锤".chars() {
        assert!(!variants.contains_key(&c));
    }
    std::sync::Arc::make_mut(&mut characters).insert('甲', '馆');
    assert!(!context_map(SimplifiedContextMode::Variants, &characters, &reverse, knows).contains_key(&'馆'));
}
