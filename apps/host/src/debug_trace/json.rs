use std::fmt::Write as _;

pub struct JsonObj {
    buf: String,
    first: bool,
}

impl JsonObj {
    pub fn new() -> Self {
        let mut buf = String::with_capacity(256);
        buf.push('{');
        Self { buf, first: true }
    }

    fn key(&mut self, k: &str) {
        if !self.first {
            self.buf.push(',');
        }
        self.first = false;
        write_escaped_str(&mut self.buf, k);
        self.buf.push(':');
    }

    pub fn str(&mut self, k: &str, v: &str) {
        self.key(k);
        write_escaped_str(&mut self.buf, v);
    }

    pub fn opt_str(&mut self, k: &str, v: Option<&str>) {
        match v {
            Some(s) => self.str(k, s),
            None => {
                self.key(k);
                self.buf.push_str("null");
            }
        }
    }

    pub fn bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.buf.push_str(if v { "true" } else { "false" });
    }

    pub fn u64(&mut self, k: &str, v: u64) {
        self.key(k);
        let _ = write!(self.buf, "{v}");
    }

    pub fn i64(&mut self, k: &str, v: i64) {
        self.key(k);
        let _ = write!(self.buf, "{v}");
    }

    pub fn obj(&mut self, k: &str, f: impl FnOnce(&mut JsonObj)) {
        self.key(k);
        let mut child = JsonObj::new();
        f(&mut child);
        self.buf.push_str(&child.finish());
    }

    pub fn str_arr(&mut self, k: &str, items: &[String]) {
        self.key(k);
        self.buf.push('[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            write_escaped_str(&mut self.buf, item);
        }
        self.buf.push(']');
    }

    pub fn f64_arr(&mut self, k: &str, items: &[f64]) {
        self.key(k);
        self.buf.push('[');
        for (i, &v) in items.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            if v.is_finite() {
                let _ = write!(self.buf, "{v:.6}");
            } else {
                self.buf.push_str("null");
            }
        }
        self.buf.push(']');
    }

    pub fn obj_arr<T>(&mut self, k: &str, items: &[T], mut f: impl FnMut(&mut JsonObj, &T)) {
        self.key(k);
        self.buf.push('[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.buf.push(',');
            }
            let mut child = JsonObj::new();
            f(&mut child, item);
            self.buf.push_str(&child.finish());
        }
        self.buf.push(']');
    }

    pub fn finish(mut self) -> String {
        self.buf.push('}');
        self.buf
    }
}

pub fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
