pub mod binary;
#[cfg(test)]
mod binary_tests;
mod core;
mod layer;
pub(in crate::predict) mod order;
mod storage;

pub(crate) use self::core::Hit;
pub use self::core::IndexCore;
pub use layer::Index;
pub(in crate::predict) use layer::{IndexLayer, Merge, Pos};
pub(crate) use storage::{ENT_BYTES, Ent, Ents, EntsView, Prefixes, PrefixesView, SylTables, U32View, U32s, ent_order};
