//! Clean-room Apache-2.0 Thompson NFA / PikeVM regular expression engine (stdlib-only).
//!
//! Used exclusively by the restricted Rime double-pinyin algebra evaluator over the fixed
//! 413-entry canonical Hanyu Pinyin syllable set.
//!
//! Worst-case time complexity is strictly O(|pattern| * |input|) per search (zero backtracking,
//! immune to catastrophic ReDoS such as `a?`×31 + `b` and `(a|a)*b`), with an explicit global
//! NFA instruction step budget (`step_budget`) and compile-time + runtime empty-match rejection.

use super::scheme::SchemeError;

pub(crate) const MAX_PATTERN_BYTES: usize = 64;
pub(crate) const MAX_CAPTURES: usize = 9;
const MAX_SLOTS: usize = (MAX_CAPTURES + 1) * 2;
const NONE_SLOT: u16 = u16::MAX;
const MAX_INSTS: usize = 256;
const MAX_PARSE_DEPTH: usize = 16;

/// Reusable scratch buffers for `PikeRegex` execution (zero heap allocation per match).
pub(crate) struct PikeVmScratch {
    clist: Vec<Thread>,
    nlist: Vec<Thread>,
    stack: Vec<(usize, [u16; MAX_SLOTS])>,
    visited: [u32; MAX_INSTS],
    gen: u32,
}

impl PikeVmScratch {
    pub(crate) fn new() -> Self {
        Self {
            clist: Vec::with_capacity(32),
            nlist: Vec::with_capacity(32),
            stack: Vec::with_capacity(32),
            visited: [0; MAX_INSTS],
            gen: 0,
        }
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.visited.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

#[derive(Clone)]
enum Inst {
    Char(char),
    Any,
    Class { negated: bool, ranges: Vec<(char, char)> },
    AnchorStart,
    AnchorEnd,
    Save(usize),
    Jmp(usize),
    Split(usize, usize),
    Match,
}

#[derive(Clone)]
enum Ast {
    Literal(char),
    Any,
    Class { negated: bool, ranges: Vec<(char, char)> },
    AnchorStart,
    AnchorEnd,
    Group { index: Option<usize>, body: Box<Ast> },
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Star(Box<Ast>),
    Plus(Box<Ast>),
    Quest(Box<Ast>),
}

/// Compiled PikeVM program for a single restricted regex pattern.
pub(crate) struct PikeRegex {
    insts: Vec<Inst>,
    capture_count: usize,
}

/// Parsed replacement piece for `xform`/`derive`/`abbrev`.
#[derive(Clone)]
pub(crate) enum ReplPart {
    Literal(char),
    Group(usize),
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    captures: usize,
    depth: usize,
    _marker: std::marker::PhantomData<&'a str>,
}

impl<'a> Parser<'a> {
    fn new(pat: &'a str) -> Self {
        Self { chars: pat.chars().collect(), pos: 0, captures: 0, depth: 0, _marker: std::marker::PhantomData }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_expr(&mut self) -> Result<Ast, SchemeError> {
        let mut branches = Vec::new();
        branches.push(self.parse_branch()?);
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_branch()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_branch(&mut self) -> Result<Ast, SchemeError> {
        let mut pieces = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            pieces.push(self.parse_piece()?);
        }
        if pieces.is_empty() {
            return Err(SchemeError::Invalid); // reject empty pattern / empty branch
        }
        if pieces.len() == 1 {
            Ok(pieces.pop().unwrap())
        } else {
            Ok(Ast::Concat(pieces))
        }
    }

    fn parse_piece(&mut self) -> Result<Ast, SchemeError> {
        let atom = self.parse_atom()?;
        match self.peek() {
            Some('*') | Some('+') | Some('?') => {
                if matches!(atom, Ast::AnchorStart | Ast::AnchorEnd) {
                    return Err(SchemeError::Invalid);
                }
                let q = self.next().unwrap();
                // Reject stacked quantifiers and bounded quantifiers `{m,n}`.
                if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
                    return Err(SchemeError::Invalid);
                }
                Ok(match q {
                    '*' => Ast::Star(Box::new(atom)),
                    '+' => Ast::Plus(Box::new(atom)),
                    '?' => Ast::Quest(Box::new(atom)),
                    _ => unreachable!(),
                })
            }
            Some('{') => Err(SchemeError::Invalid), // bounded quantifiers explicitly rejected
            _ => Ok(atom),
        }
    }

    fn parse_atom(&mut self) -> Result<Ast, SchemeError> {
        let c = self.next().ok_or(SchemeError::Invalid)?;
        match c {
            '^' => Ok(Ast::AnchorStart),
            '$' => Ok(Ast::AnchorEnd),
            '.' => Ok(Ast::Any),
            '*' | '+' | '?' | ')' | ']' | '{' | '}' | '|' => Err(SchemeError::Invalid),
            '(' => {
                self.depth += 1;
                if self.depth > MAX_PARSE_DEPTH {
                    return Err(SchemeError::Invalid);
                }
                let index = if self.peek() == Some('?') {
                    self.pos += 1;
                    // Allow non-capturing `(?:...)`; reject all lookarounds `(?=...)`, `(?!...)`, `(?<=...)`, etc.
                    if self.next() != Some(':') {
                        return Err(SchemeError::Invalid);
                    }
                    None
                } else {
                    self.captures += 1;
                    if self.captures > MAX_CAPTURES {
                        return Err(SchemeError::Invalid);
                    }
                    Some(self.captures)
                };
                let body = self.parse_expr()?;
                if self.next() != Some(')') {
                    return Err(SchemeError::Invalid);
                }
                self.depth -= 1;
                Ok(Ast::Group { index, body: Box::new(body) })
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape(),
            lit => Ok(Ast::Literal(lit)),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast, SchemeError> {
        let esc = self.next().ok_or(SchemeError::Invalid)?;
        // Reject pattern backreferences `\0`..`\9` and unsupported PCRE shorthands.
        if esc.is_ascii_digit() {
            return Err(SchemeError::Invalid);
        }
        match esc {
            '\\' | '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '/' | '-' | ';' => {
                Ok(Ast::Literal(esc))
            }
            _ => Err(SchemeError::Invalid),
        }
    }

    fn parse_class_char(&mut self) -> Result<char, SchemeError> {
        let c = self.next().ok_or(SchemeError::Invalid)?;
        if c == '\\' {
            let esc = self.next().ok_or(SchemeError::Invalid)?;
            if esc.is_ascii_digit() {
                return Err(SchemeError::Invalid);
            }
            match esc {
                '\\' | '-' | ']' | '[' | '^' | '/' | '.' | '$' | '*' | '+' | '?' | '(' | ')' | '{' | '}' | '|'
                | ';' => Ok(esc),
                _ => Err(SchemeError::Invalid),
            }
        } else {
            Ok(c)
        }
    }

    fn parse_class(&mut self) -> Result<Ast, SchemeError> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while let Some(c) = self.peek() {
            if c == ']' && !ranges.is_empty() {
                self.pos += 1;
                return Ok(Ast::Class { negated, ranges });
            }
            if c == ']' {
                return Err(SchemeError::Invalid); // empty class `[]` or `[^]`
            }
            let lo = self.parse_class_char()?;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&n| n != ']') {
                self.pos += 1;
                let hi = self.parse_class_char()?;
                if lo > hi {
                    return Err(SchemeError::Invalid);
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Err(SchemeError::Invalid) // unclosed `[`
    }
}

fn emit(ast: &Ast, insts: &mut Vec<Inst>) -> Result<(), SchemeError> {
    if insts.len() >= MAX_INSTS {
        return Err(SchemeError::Invalid);
    }
    match ast {
        Ast::Literal(c) => insts.push(Inst::Char(*c)),
        Ast::Any => insts.push(Inst::Any),
        Ast::Class { negated, ranges } => insts.push(Inst::Class { negated: *negated, ranges: ranges.clone() }),
        Ast::AnchorStart => insts.push(Inst::AnchorStart),
        Ast::AnchorEnd => insts.push(Inst::AnchorEnd),
        Ast::Group { index, body } => {
            if let Some(idx) = index {
                insts.push(Inst::Save(idx * 2));
                emit(body, insts)?;
                insts.push(Inst::Save(idx * 2 + 1));
            } else {
                emit(body, insts)?;
            }
        }
        Ast::Concat(items) => {
            for item in items {
                emit(item, insts)?;
            }
        }
        Ast::Alt(branches) => {
            // Compile left-biased chain of Splits.
            let mut jmp_patches = Vec::with_capacity(branches.len());
            for (i, br) in branches.iter().enumerate() {
                if i + 1 < branches.len() {
                    let split_pc = insts.len();
                    insts.push(Inst::Split(split_pc + 1, 0));
                    emit(br, insts)?;
                    let jmp_pc = insts.len();
                    insts.push(Inst::Jmp(0));
                    jmp_patches.push(jmp_pc);
                    let next_pc = insts.len();
                    if let Inst::Split(_, ref mut second) = insts[split_pc] {
                        *second = next_pc;
                    }
                } else {
                    emit(br, insts)?;
                }
            }
            let end_pc = insts.len();
            for jmp_pc in jmp_patches {
                if let Inst::Jmp(ref mut target) = insts[jmp_pc] {
                    *target = end_pc;
                }
            }
        }
        Ast::Quest(body) => {
            let split_pc = insts.len();
            insts.push(Inst::Split(split_pc + 1, 0));
            emit(body, insts)?;
            let end_pc = insts.len();
            if let Inst::Split(_, ref mut second) = insts[split_pc] {
                *second = end_pc;
            }
        }
        Ast::Star(body) => {
            let split_pc = insts.len();
            insts.push(Inst::Split(split_pc + 1, 0));
            emit(body, insts)?;
            insts.push(Inst::Jmp(split_pc));
            let end_pc = insts.len();
            if let Inst::Split(_, ref mut second) = insts[split_pc] {
                *second = end_pc;
            }
        }
        Ast::Plus(body) => {
            let start_pc = insts.len();
            emit(body, insts)?;
            let split_pc = insts.len();
            insts.push(Inst::Split(start_pc, split_pc + 1));
        }
    }
    if insts.len() > MAX_INSTS {
        return Err(SchemeError::Invalid);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Thread {
    pc: usize,
    slots: [u16; MAX_SLOTS],
}

impl PikeRegex {
    /// Compiles a restricted regex pattern (`<= 64 B`) and rejects patterns capable of matching `""`.
    pub(crate) fn compile(
        pat: &str,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Self, SchemeError> {
        Self::compile_inner(pat, false, scratch, steps, max_steps)
    }

    /// Like `compile`, but the program only matches when the pattern spans the whole input
    /// (librime `regex_match`, used by `erase`); `is_match` then means "full match".
    pub(crate) fn compile_full(
        pat: &str,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Self, SchemeError> {
        Self::compile_inner(pat, true, scratch, steps, max_steps)
    }

    fn compile_inner(
        pat: &str,
        full: bool,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Self, SchemeError> {
        if pat.is_empty() || pat.len() > MAX_PATTERN_BYTES {
            return Err(SchemeError::Invalid);
        }
        let mut p = Parser::new(pat);
        let ast = p.parse_expr()?;
        if p.pos != p.chars.len() {
            return Err(SchemeError::Invalid);
        }
        let mut insts = Vec::with_capacity(pat.len() * 2 + 8);
        if full {
            insts.push(Inst::AnchorStart);
            insts.push(Inst::Save(0));
            emit(&ast, &mut insts)?;
            insts.push(Inst::AnchorEnd);
        } else {
            // Unanchored search prefix: prefer starting at current pos over advancing via Any.
            insts.push(Inst::Split(3, 1));
            insts.push(Inst::Any);
            insts.push(Inst::Jmp(0));
            insts.push(Inst::Save(0));
            emit(&ast, &mut insts)?;
        }
        insts.push(Inst::Save(1));
        insts.push(Inst::Match);
        if insts.len() > MAX_INSTS {
            return Err(SchemeError::Invalid);
        }
        let re = Self { insts, capture_count: p.captures };
        // Reject any pattern that can match the empty string (prevents zero-width / infinite replacement).
        if re.find_from("", 0, scratch, steps, max_steps)?.is_some() {
            return Err(SchemeError::Invalid);
        }
        Ok(re)
    }

    /// Parses and validates a replacement string against this regex's capture count (`$1..$N`).
    pub(crate) fn parse_replacement(&self, repl: &str) -> Result<Vec<ReplPart>, SchemeError> {
        let mut parts = Vec::new();
        let mut chars = repl.chars();
        while let Some(c) = chars.next() {
            if c == '$' {
                let next = chars.next().ok_or(SchemeError::Invalid)?;
                if next.is_ascii_digit() {
                    let g = (next as u8 - b'0') as usize;
                    if g == 0 || g > self.capture_count {
                        return Err(SchemeError::Invalid);
                    }
                    parts.push(ReplPart::Group(g));
                } else if next == '$' {
                    parts.push(ReplPart::Literal('$'));
                } else {
                    return Err(SchemeError::Invalid);
                }
            } else if c == '\\' {
                let next = chars.next().ok_or(SchemeError::Invalid)?;
                if next.is_ascii_digit() {
                    return Err(SchemeError::Invalid);
                }
                parts.push(ReplPart::Literal(next));
            } else {
                parts.push(ReplPart::Literal(c));
            }
        }
        Ok(parts)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        &self,
        list: &mut Vec<Thread>,
        stack: &mut Vec<(usize, [u16; MAX_SLOTS])>,
        pc: usize,
        mut slots: [u16; MAX_SLOTS],
        pos: u16,
        input_len: u16,
        visited: &mut [u32; MAX_INSTS],
        gen: u32,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<(), SchemeError> {
        stack.clear();
        stack.push((pc, slots));
        while let Some((cur_pc, cur_slots)) = stack.pop() {
            if visited[cur_pc] == gen {
                continue;
            }
            visited[cur_pc] = gen;
            *steps += 1;
            if *steps > max_steps {
                return Err(SchemeError::Invalid);
            }
            match &self.insts[cur_pc] {
                Inst::Jmp(target) => {
                    stack.push((*target, cur_slots));
                }
                Inst::Split(first, second) => {
                    // Push second first so first is popped and explored first (leftmost-first priority).
                    stack.push((*second, cur_slots));
                    stack.push((*first, cur_slots));
                }
                Inst::Save(slot) => {
                    slots = cur_slots;
                    if *slot < MAX_SLOTS {
                        slots[*slot] = pos;
                    }
                    stack.push((cur_pc + 1, slots));
                }
                Inst::AnchorStart => {
                    if pos == 0 {
                        stack.push((cur_pc + 1, cur_slots));
                    }
                }
                Inst::AnchorEnd => {
                    if pos == input_len {
                        stack.push((cur_pc + 1, cur_slots));
                    }
                }
                Inst::Char(_) | Inst::Any | Inst::Class { .. } | Inst::Match => {
                    list.push(Thread { pc: cur_pc, slots: cur_slots });
                }
            }
        }
        Ok(())
    }

    /// Finds the leftmost-first match in `input` starting search at byte offset `start_byte`.
    /// Returns capture slots `[start0, end0, start1, end1, ...]` on match (`NONE_SLOT` = unset).
    pub(crate) fn find_from(
        &self,
        input: &str,
        start_byte: usize,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Option<[u16; MAX_SLOTS]>, SchemeError> {
        let input_len = u16::try_from(input.len()).map_err(|_| SchemeError::Invalid)?;
        if input_len == NONE_SLOT || start_byte > input.len() {
            return Err(SchemeError::Invalid);
        }
        scratch.clist.clear();
        scratch.nlist.clear();
        let mut gen = scratch.next_gen();
        let init_slots = [NONE_SLOT; MAX_SLOTS];

        self.add_thread(
            &mut scratch.clist,
            &mut scratch.stack,
            0,
            init_slots,
            start_byte as u16,
            input_len,
            &mut scratch.visited,
            gen,
            steps,
            max_steps,
        )?;

        let mut best: Option<[u16; MAX_SLOTS]> = None;
        let tail = &input[start_byte..];
        let mut char_iter = tail.char_indices();

        loop {
            let cur_char_opt = char_iter.next().map(|(rel, ch)| (ch, (start_byte + rel + ch.len_utf8()) as u16));
            gen = scratch.next_gen();
            scratch.nlist.clear();

            for idx in 0..scratch.clist.len() {
                let th = scratch.clist[idx];
                match &self.insts[th.pc] {
                    Inst::Match => {
                        best = Some(th.slots);
                        // Drop all lower-priority threads at this position; higher-priority threads
                        // that already stepped into `nlist` continue for greedy extension.
                        break;
                    }
                    Inst::Char(expected) => {
                        if let Some((ch, next_pos)) = cur_char_opt {
                            if ch == *expected {
                                self.add_thread(
                                    &mut scratch.nlist,
                                    &mut scratch.stack,
                                    th.pc + 1,
                                    th.slots,
                                    next_pos,
                                    input_len,
                                    &mut scratch.visited,
                                    gen,
                                    steps,
                                    max_steps,
                                )?;
                            }
                        }
                    }
                    Inst::Any => {
                        if let Some((_, next_pos)) = cur_char_opt {
                            self.add_thread(
                                &mut scratch.nlist,
                                &mut scratch.stack,
                                th.pc + 1,
                                th.slots,
                                next_pos,
                                input_len,
                                &mut scratch.visited,
                                gen,
                                steps,
                                max_steps,
                            )?;
                        }
                    }
                    Inst::Class { negated, ranges } => {
                        if let Some((ch, next_pos)) = cur_char_opt {
                            let in_set = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
                            if in_set ^ *negated {
                                self.add_thread(
                                    &mut scratch.nlist,
                                    &mut scratch.stack,
                                    th.pc + 1,
                                    th.slots,
                                    next_pos,
                                    input_len,
                                    &mut scratch.visited,
                                    gen,
                                    steps,
                                    max_steps,
                                )?;
                            }
                        }
                    }
                    _ => {}
                }
            }

            std::mem::swap(&mut scratch.clist, &mut scratch.nlist);
            if cur_char_opt.is_none() || scratch.clist.is_empty() {
                break;
            }
        }

        Ok(best)
    }

    /// Returns whether `input` contains a match for this regex.
    pub(crate) fn is_match(
        &self,
        input: &str,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<bool, SchemeError> {
        Ok(self.find_from(input, 0, scratch, steps, max_steps)?.is_some())
    }

    /// Replaces all non-overlapping matches in `input` with `repl`, rejecting zero-width matches
    /// and aborting immediately if the resulting string exceeds `max_out_bytes`.
    pub(crate) fn replace_all(
        &self,
        input: &str,
        repl: &[ReplPart],
        max_out_bytes: usize,
        scratch: &mut PikeVmScratch,
        steps: &mut usize,
        max_steps: usize,
    ) -> Result<Option<String>, SchemeError> {
        let Some(first_slots) = self.find_from(input, 0, scratch, steps, max_steps)? else {
            return Ok(None);
        };
        let mut out = String::with_capacity(max_out_bytes);
        let mut cursor = 0usize;
        let mut cur_slots = first_slots;

        loop {
            let (s0, e0) = (cur_slots[0], cur_slots[1]);
            if s0 == NONE_SLOT || e0 == NONE_SLOT {
                return Err(SchemeError::Invalid);
            }
            let (m_start, m_end) = (s0 as usize, e0 as usize);
            if m_start >= m_end || m_start < cursor || m_end > input.len() {
                return Err(SchemeError::Invalid); // reject zero-width match
            }
            if out.len() + (m_start - cursor) > max_out_bytes {
                return Err(SchemeError::Invalid);
            }
            out.push_str(&input[cursor..m_start]);
            for part in repl {
                match part {
                    ReplPart::Literal(c) => {
                        if out.len() + c.len_utf8() > max_out_bytes {
                            return Err(SchemeError::Invalid);
                        }
                        out.push(*c);
                    }
                    ReplPart::Group(g) => {
                        let (gs_raw, ge_raw) = (cur_slots[g * 2], cur_slots[g * 2 + 1]);
                        if gs_raw != NONE_SLOT && ge_raw != NONE_SLOT {
                            let (gs, ge) = (gs_raw as usize, ge_raw as usize);
                            if gs <= ge && ge <= input.len() {
                                if out.len() + (ge - gs) > max_out_bytes {
                                    return Err(SchemeError::Invalid);
                                }
                                out.push_str(&input[gs..ge]);
                            }
                        }
                    }
                }
            }
            cursor = m_end;
            if cursor >= input.len() {
                break;
            }
            match self.find_from(input, cursor, scratch, steps, max_steps)? {
                Some(next_slots) => cur_slots = next_slots,
                None => break,
            }
        }

        if out.len() + (input.len() - cursor) > max_out_bytes {
            return Err(SchemeError::Invalid);
        }
        out.push_str(&input[cursor..]);
        Ok(Some(out))
    }
}
