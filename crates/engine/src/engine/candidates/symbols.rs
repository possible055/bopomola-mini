use crate::engine::candidates::Cands;
use crate::engine::{Engine, EngineError};
use crate::symbols::SYMBOLS;

/// What a symbol table window lists.
#[derive(Clone, Copy)]
pub(in crate::engine) enum SymbolLevel {
    Categories,
    Category(usize),
}

impl Engine {
    pub(in crate::engine) fn symbols_open(&self) -> bool {
        self.cands.as_ref().is_some_and(|c| c.symbols.is_some())
    }

    /// Ends what the backtick opened, the leader or the symbol table.
    pub(in crate::engine) fn close_backtick(&mut self) {
        self.backtick_leader = false;
        if self.symbols_open() {
            self.cands = None;
        }
    }

    /// `sel`: the category to select.
    pub(in crate::engine) fn open_symbol_categories(&mut self, sel: usize) {
        let list = SYMBOLS.iter().map(|&(name, _)| (name.to_string(), 1)).collect();
        self.open_symbols(SymbolLevel::Categories, list, sel);
    }

    fn open_symbols(&mut self, level: SymbolLevel, list: Vec<(String, usize)>, sel: usize) {
        let mut c = Cands::new(list, self.cand_vertical, self.key_scheme == 1, self.vertical_expand);
        c.symbols = Some(level);
        c.sel = sel;
        self.cands = Some(c.reclamped());
    }

    /// Esc and Backspace: from a category's symbols back to the categories, from there out.
    pub(in crate::engine) fn leave_symbols(&mut self, level: SymbolLevel) {
        match level {
            SymbolLevel::Categories => self.cands = None,
            SymbolLevel::Category(i) => self.open_symbol_categories(i),
        }
    }

    /// The window is already taken from `cands`.
    pub(in crate::engine) fn choose_symbol(&mut self, level: SymbolLevel, idx: usize) -> Result<(), EngineError> {
        let symbol = match level {
            SymbolLevel::Categories => {
                let (name, symbols) = SYMBOLS[idx];
                if !symbols.is_empty() {
                    let list = symbols.chars().map(|c| (c.to_string(), 1)).collect();
                    self.open_symbols(SymbolLevel::Category(idx), list, 0);
                    return Ok(());
                }
                name.chars().next()
            }
            SymbolLevel::Category(i) => SYMBOLS[i].1.chars().nth(idx),
        };
        if let Some(symbol) = symbol {
            let commit = self.insert_punct(symbol)?.commit;
            if !commit.is_empty() {
                self.commit_out = Some(commit);
            }
        }
        Ok(())
    }
}
