use crate::diag::{RumError, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub value: &'a str,
    pub start: usize,
    pub end: usize,
}

impl<'a> Token<'a> {
    pub fn span(&self, filename: &str) -> Span {
        Span::new(filename, self.start, self.end)
    }
}

const RESERVED: &[&str] = &[
    "def", "extern", "Bool", "Nat", "Vec", "fun", "if", "then", "else", "true", "false", "zero",
    "succ", "iter",
];

pub fn is_identifier(word: &str) -> bool {
    if word.is_empty() || RESERVED.contains(&word) {
        return false;
    }
    let mut bytes = word.bytes();
    match bytes.next() {
        Some(b) if b.is_ascii_alphabetic() || b == b'_' => {}
        _ => return false,
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn is_ascii_decimal(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

pub fn is_all_ascii(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] >= 128 {
            return false;
        }
        i += 1;
    }
    true
}

pub fn strip_leading_zeros(word: &str) -> &str {
    let trimmed = word.trim_start_matches('0');
    if trimmed.is_empty() {
        "0"
    } else {
        trimmed
    }
}

pub fn parse_u32_ascii(word: &str) -> Option<u32> {
    let bytes = word.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut start = 0usize;
    while start < bytes.len() && bytes[start] == b'0' {
        start += 1;
    }
    let rest = &bytes[start..];
    if rest.is_empty() {
        return Some(0);
    }
    if rest.len() > 10 {
        return None;
    }
    let mut acc: u32 = 0;
    for &b in rest {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(acc)
}

pub fn parse_u64_ascii(word: &str) -> Option<u64> {
    let bytes = word.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

/// Zero-allocation streaming lexer yielding borrowed token substrings over `source`.
pub struct Lexer<'a> {
    source: &'a str,
    filename: &'a str,
    pos: usize,
    ascii: bool,
}

impl<'a> Lexer<'a> {
    pub fn new(source: &'a str, filename: &'a str) -> Self {
        Self {
            source,
            filename,
            pos: 0,
            ascii: is_all_ascii(source.as_bytes()),
        }
    }

    pub fn eof(&self) -> Token<'a> {
        let eof = self.source.len();
        Token {
            value: "",
            start: eof,
            end: eof,
        }
    }

    fn peek_char(&self, at: usize) -> Option<(char, usize)> {
        if self.ascii {
            return self.source.as_bytes().get(at).map(|&b| (b as char, 1));
        }
        let b = *self.source.as_bytes().get(at)?;
        if b < 128 {
            return Some((b as char, 1));
        }
        let rest = self.source.get(at..)?;
        let ch = rest.chars().next()?;
        Some((ch, ch.len_utf8()))
    }

    fn next_ascii_token(&mut self) -> Result<Token<'a>, RumError> {
        let bytes = self.source.as_bytes();
        let len = bytes.len();
        let mut idx = self.pos;
        let mut in_comment = false;
        while idx < len {
            let b = bytes[idx];
            if in_comment {
                idx += 1;
                if b == b'\r' || b == b'\n' {
                    in_comment = false;
                }
                continue;
            }
            if b.is_ascii_whitespace() {
                idx += 1;
                continue;
            }
            if b == b'#' {
                idx += 1;
                in_comment = true;
                continue;
            }
            break;
        }
        if idx >= len {
            self.pos = len;
            return Ok(self.eof());
        }
        let start = idx;
        let b = bytes[start];
        if (b == b'-' || b == b'=') && bytes.get(start + 1) == Some(&b'>') {
            let end = start + 2;
            self.pos = end;
            return Ok(Token {
                value: self.source.get(start..end).unwrap_or(""),
                start,
                end,
            });
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let mut end = start + 1;
            while end < len {
                let c = bytes[end];
                if c.is_ascii_alphanumeric() || c == b'_' {
                    end += 1;
                } else {
                    break;
                }
            }
            self.pos = end;
            return Ok(Token {
                value: self.source.get(start..end).unwrap_or(""),
                start,
                end,
            });
        }
        if b.is_ascii_digit() {
            let mut end = start + 1;
            let mut all_digits = true;
            while end < len {
                let c = bytes[end];
                if c.is_ascii_digit() {
                    end += 1;
                } else if c.is_ascii_alphanumeric() || c == b'_' {
                    all_digits = false;
                    end += 1;
                } else {
                    break;
                }
            }
            self.pos = end;
            let word = self.source.get(start..end).unwrap_or("");
            if !all_digits {
                return Err(RumError::diagnostic(
                    "R0004",
                    "malformed numeral",
                    Span::new(self.filename, start, end),
                    "Use ASCII digits 0 to 9.",
                ));
            }
            if parse_u32_ascii(word).is_none() {
                return Err(RumError::diagnostic(
                    "R0003",
                    "numeral above u32",
                    Span::new(self.filename, start, end),
                    "Use at most 4294967295.",
                ));
            }
            return Ok(Token {
                value: word,
                start,
                end,
            });
        }
        let end = start + 1;
        self.pos = end;
        Ok(Token {
            value: self.source.get(start..end).unwrap_or(""),
            start,
            end,
        })
    }

    pub fn next_token(&mut self) -> Result<Token<'a>, RumError> {
        if self.ascii {
            return self.next_ascii_token();
        }
        let mut idx = self.pos;
        loop {
            let Some((ch, w)) = self.peek_char(idx) else {
                self.pos = self.source.len();
                return Ok(self.eof());
            };
            let is_ws = if ch.is_ascii() {
                ch.is_ascii_whitespace()
            } else {
                ch.is_whitespace()
            };
            if is_ws {
                idx += w;
                continue;
            }
            if ch == '#' {
                idx += w;
                while let Some((c, cw)) = self.peek_char(idx) {
                    idx += cw;
                    if c == '\r' || c == '\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }

        let start = idx;
        let Some((ch, w)) = self.peek_char(start) else {
            self.pos = self.source.len();
            return Ok(self.eof());
        };

        if ch == '-' {
            if let Some(('>', _)) = self.peek_char(start + w) {
                let end = start + 2;
                self.pos = end;
                return Ok(Token {
                    value: self.source.get(start..end).unwrap_or(""),
                    start,
                    end,
                });
            }
        }
        if ch == '=' {
            if let Some(('>', _)) = self.peek_char(start + w) {
                let end = start + 2;
                self.pos = end;
                return Ok(Token {
                    value: self.source.get(start..end).unwrap_or(""),
                    start,
                    end,
                });
            }
        }
        if ch.is_ascii() && (ch.is_ascii_alphabetic() || ch == '_') {
            let mut end = start + w;
            while let Some((c, cw)) = self.peek_char(end) {
                if c.is_ascii() && (c.is_ascii_alphanumeric() || c == '_') {
                    end += cw;
                } else {
                    break;
                }
            }
            self.pos = end;
            return Ok(Token {
                value: self.source.get(start..end).unwrap_or(""),
                start,
                end,
            });
        }
        let is_num = if ch.is_ascii() {
            ch.is_ascii_digit()
        } else {
            ch.is_numeric()
        };
        if is_num {
            let mut end = start + w;
            while let Some((c, cw)) = self.peek_char(end) {
                let cont = if c.is_ascii() {
                    c.is_ascii_alphanumeric() || c == '_'
                } else {
                    c.is_alphanumeric()
                };
                if cont {
                    end += cw;
                } else {
                    break;
                }
            }
            self.pos = end;
            let word = self.source.get(start..end).unwrap_or("");
            if !is_ascii_decimal(word) {
                return Err(RumError::diagnostic(
                    "R0004",
                    "malformed numeral",
                    Span::new(self.filename, start, end),
                    "Use ASCII digits 0 to 9.",
                ));
            }
            let digits = strip_leading_zeros(word);
            if (digits.len(), digits) > (10, "4294967295") {
                return Err(RumError::diagnostic(
                    "R0003",
                    "numeral above u32",
                    Span::new(self.filename, start, end),
                    "Use at most 4294967295.",
                ));
            }
            return Ok(Token {
                value: word,
                start,
                end,
            });
        }
        let end = start + w;
        self.pos = end;
        Ok(Token {
            value: self.source.get(start..end).unwrap_or(""),
            start,
            end,
        })
    }
}

pub fn lex<'a>(source: &'a str, filename: &'a str) -> Result<Vec<Token<'a>>, RumError> {
    let mut lexer = Lexer::new(source, filename);
    let mut tokens = Vec::with_capacity(source.len().saturating_div(2).saturating_add(1).min(4096));
    loop {
        let tok = lexer.next_token()?;
        let done = tok.value.is_empty();
        tokens.push(tok);
        if done {
            break;
        }
    }
    Ok(tokens)
}
