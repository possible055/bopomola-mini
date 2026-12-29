use std::fmt::Write;

pub(crate) fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn fmt_f64(v: f64) -> String {
    if v.is_finite() { format!("{v:.6}") } else { "null".to_string() }
}

pub(crate) fn fmt_f64_sci(v: f64) -> String {
    if v.is_finite() { format!("{v:.6e}") } else { "null".to_string() }
}

pub(crate) struct JsonObj {
    fields: Vec<(String, String)>,
}

impl JsonObj {
    pub(crate) fn new() -> Self {
        Self { fields: Vec::new() }
    }

    pub(crate) fn raw(mut self, k: &str, v: String) -> Self {
        self.fields.push((k.to_string(), v));
        self
    }

    pub(crate) fn str(self, k: &str, v: &str) -> Self {
        self.raw(k, escape_str(v))
    }

    pub(crate) fn opt_str(self, k: &str, v: Option<&str>) -> Self {
        match v {
            Some(s) => self.str(k, s),
            None => self.raw(k, "null".to_string()),
        }
    }

    pub(crate) fn bool(self, k: &str, v: bool) -> Self {
        self.raw(k, if v { "true" } else { "false" }.to_string())
    }

    pub(crate) fn u64(self, k: &str, v: u64) -> Self {
        self.raw(k, v.to_string())
    }

    pub(crate) fn usize(self, k: &str, v: usize) -> Self {
        self.raw(k, v.to_string())
    }

    pub(crate) fn f64(self, k: &str, v: f64) -> Self {
        self.raw(k, fmt_f64(v))
    }

    pub(crate) fn f64_sci(self, k: &str, v: f64) -> Self {
        self.raw(k, fmt_f64_sci(v))
    }

    pub(crate) fn obj(self, k: &str, v: JsonObj) -> Self {
        self.raw(k, v.finish())
    }

    pub(crate) fn arr(self, k: &str, v: JsonArr) -> Self {
        self.raw(k, v.finish())
    }

    pub(crate) fn finish(self) -> String {
        let mut out = String::from("{");
        for (i, (k, v)) in self.fields.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&escape_str(k));
            out.push(':');
            out.push_str(v);
        }
        out.push('}');
        out
    }
}

pub(crate) struct JsonArr {
    items: Vec<String>,
}

impl JsonArr {
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(crate) fn push_raw(&mut self, v: String) {
        self.items.push(v);
    }

    pub(crate) fn push_str(&mut self, v: &str) {
        self.items.push(escape_str(v));
    }

    pub(crate) fn push_f64(&mut self, v: f64) {
        self.items.push(fmt_f64(v));
    }

    pub(crate) fn push_obj(&mut self, v: JsonObj) {
        self.items.push(v.finish());
    }

    pub(crate) fn finish(self) -> String {
        let mut out = String::from("[");
        for (i, item) in self.items.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(item);
        }
        out.push(']');
        out
    }
}

pub(crate) fn pretty_json(compact: &str) -> String {
    let mut out = String::with_capacity(compact.len() + compact.len() / 4);
    let mut indent = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let push_indent = |buf: &mut String, n: usize| {
        for _ in 0..n {
            buf.push_str("  ");
        }
    };
    let mut chars = compact.char_indices();
    while let Some((at, ch)) = chars.next() {
        if in_str {
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                out.push(ch);
            }
            '[' if let Some(len) =
                compact[at..].find(']').filter(|&n| !compact[at + 1..at + n].contains(['[', '{', '"'])) =>
            {
                out.push_str(&compact[at..=at + len]);
                chars.by_ref().take_while(|&(i, _)| i < at + len).for_each(drop);
            }
            '{' | '[' => {
                out.push(ch);
                indent += 1;
                out.push('\n');
                push_indent(&mut out, indent);
            }
            '}' | ']' => {
                indent = indent.saturating_sub(1);
                out.push('\n');
                push_indent(&mut out, indent);
                out.push(ch);
            }
            ',' => {
                out.push(ch);
                out.push('\n');
                push_indent(&mut out, indent);
            }
            ':' => {
                out.push_str(": ");
            }
            c if c.is_ascii_whitespace() => {}
            c => out.push(c),
        }
    }
    out.push('\n');
    out
}
