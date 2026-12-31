//! Lexing, comment stripping, and `FILE` include expansion for TRIPOLI-4 input decks.
//!
//! Handles all three comment syntaxes from the TRIPOLI-4 v12 User Guide (Ch. 6):
//! - nested `/* ... */` block comments (§6.1.2)
//! - `// ...` end-of-line comments (§6.1.3)
//! - `COMMENT ... COMMENT` pairs (§6.1.1)
//!
//! Also expands top-level `FILE <path>` includes (§6.2) and `COMPOSITION` `FILE`
//! references when a base directory is provided.

use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

const MAX_INCLUDE_DEPTH: usize = 16;

/// Byte span within a specific file in a [`SourceMap`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub file_id: usize,
    pub range: Range<usize>,
}

impl Span {
    pub fn new(file_id: usize, range: Range<usize>) -> Self {
        Self { file_id, range }
    }
}

/// One raw source file tracked in a [`SourceMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFile {
    pub path: Option<PathBuf>,
    pub text: String,
}

/// Collection of raw source files (root file at `file_id == 0`, followed by any `FILE` includes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceMap {
    pub files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn add_file(&mut self, path: Option<PathBuf>, text: String) -> usize {
        let id = self.files.len();
        self.files.push(SourceFile { path, text });
        id
    }

    pub fn file(&self, id: usize) -> &SourceFile {
        &self.files[id]
    }

    pub fn slice(&self, span: &Span) -> &str {
        &self.files[span.file_id].text[span.range.clone()]
    }

    pub fn from_str_source(text: impl Into<String>) -> Self {
        let mut sm = Self::default();
        sm.add_file(None, text.into());
        sm
    }
}

/// A single lexical token with its 1-based line number and exact byte span in raw source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub text: String,
    pub line: usize,
    pub span: Span,
}

/// Strip nested `/* ... */` block comments and `// ...` line comments while preserving
/// newlines so line numbers remain accurate.
pub fn strip_c_comments(src: &str) -> Result<String, String> {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut depth = 0usize;
    let mut line = 1usize;
    while i < bytes.len() {
        if depth == 0 && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            // Line comment: skip until '\n'.
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
            out.push(' ');
            continue;
        }
        if depth > 0 && i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
            out.push(' ');
            continue;
        }
        if bytes[i] == b'\n' {
            line += 1;
            out.push('\n');
            i += 1;
            continue;
        }
        if depth == 0 {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    if depth > 0 {
        return Err(format!(
            "unterminated /* comment (still open at line {line})"
        ));
    }
    Ok(out)
}

/// Tokenize a raw source string for `file_id`, preserving exact byte spans in `src` while
/// skipping nested `/* ... */` comments, `// ...` line comments, and `COMMENT ... COMMENT`
/// blocks (§6.1).
pub fn tokenize_file(src: &str, file_id: usize) -> Result<Vec<Token>, String> {
    let bytes = src.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut depth = 0usize;
    let mut in_comment_block = false;
    let mut comment_start_line = 0usize;

    while i < bytes.len() {
        // Handle nested `/* ... */` block comments.
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
            continue;
        }
        if depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            continue;
        }

        // Handle `// ...` line comments.
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Skip whitespace while tracking 1-based line numbers.
        let ch = src[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            if ch == '\n' {
                line += 1;
            }
            i += ch.len_utf8();
            continue;
        }

        // Scan one token up to whitespace, `/*`, or `//`.
        let tok_start = i;
        let tok_line = line;
        while i < bytes.len() {
            if i + 1 < bytes.len()
                && bytes[i] == b'/'
                && (bytes[i + 1] == b'*' || bytes[i + 1] == b'/')
            {
                break;
            }
            let c = src[i..].chars().next().unwrap();
            if c.is_whitespace() {
                break;
            }
            i += c.len_utf8();
        }
        let raw_tok = &src[tok_start..i];
        let trimmed = raw_tok.trim_end_matches(';');
        if trimmed.is_empty() {
            continue;
        }
        let tok_end = tok_start + trimmed.len();
        if trimmed == "COMMENT" {
            if !in_comment_block {
                comment_start_line = tok_line;
            }
            in_comment_block = !in_comment_block;
            continue;
        }
        if in_comment_block {
            continue;
        }
        tokens.push(Token {
            text: trimmed.to_string(),
            line: tok_line,
            span: Span::new(file_id, tok_start..tok_end),
        });
    }

    if depth > 0 {
        return Err(format!(
            "unterminated /* comment (still open at line {line})"
        ));
    }
    if in_comment_block {
        return Err(format!(
            "unterminated COMMENT block starting at line {comment_start_line}"
        ));
    }
    Ok(tokens)
}

/// Tokenize a string as `file_id == 0`, preserving exact byte spans in `src`.
pub fn tokenize_str(src: &str) -> Result<Vec<Token>, String> {
    tokenize_file(src, 0)
}

/// Tokenize `path` and recursively expand command-level `FILE <path>` includes (§6.2),
/// returning a [`SourceMap`] holding every raw source file and the unified token stream
/// with exact `(file_id, byte_range)` spans.
pub fn tokenize_with_includes(path: &Path) -> Result<(SourceMap, Vec<Token>), String> {
    let mut source_map = SourceMap::default();
    let mut tokens = Vec::new();
    let mut stack = Vec::new();
    tokenize_file_rec(path, &mut source_map, &mut tokens, &mut stack)?;
    Ok((source_map, tokens))
}

fn tokenize_file_rec(
    path: &Path,
    source_map: &mut SourceMap,
    out_tokens: &mut Vec<Token>,
    stack: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if stack.len() >= MAX_INCLUDE_DEPTH {
        return Err(format!(
            "FILE include depth exceeded ({MAX_INCLUDE_DEPTH}) at {}",
            path.display()
        ));
    }
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if stack.contains(&canon) {
        return Err(format!("cyclic FILE include involving {}", path.display()));
    }
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_id = source_map.add_file(Some(path.to_path_buf()), raw);
    let file_toks = tokenize_file(&source_map.file(file_id).text, file_id)?;

    stack.push(canon);
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut in_composition = false;
    let mut in_graph = false;

    let mut idx = 0usize;
    while idx < file_toks.len() {
        // Group consecutive tokens on the same source line.
        let line = file_toks[idx].line;
        let line_start = idx;
        while idx < file_toks.len() && file_toks[idx].line == line {
            idx += 1;
        }
        let line_toks = &file_toks[line_start..idx];
        let first = line_toks[0].text.to_ascii_uppercase();
        if first == "COMPOSITION" {
            in_composition = true;
        } else if first == "END_COMPOSITION" || first == "END_COMPO" {
            in_composition = false;
        } else if first == "GRAPH" {
            in_graph = true;
        } else if matches!(
            first.as_str(),
            "ENDGEOM" | "ENDG" | "END_GEOMETRY" | "FIN_GEOM" | "VOLU" | "SURF" | "TYPE" | "COLOR"
        ) {
            in_graph = false;
        }

        // Command-level `FILE <path>` (§6.2): outside COMPOSITION and GRAPH.
        if !in_composition && !in_graph && first == "FILE" && line_toks.len() == 2 {
            let inc_path = resolve_include(base_dir, &line_toks[1].text);
            tokenize_file_rec(&inc_path, source_map, out_tokens, stack)?;
            continue;
        }

        out_tokens.extend_from_slice(line_toks);
    }

    stack.pop();
    Ok(())
}

/// Read `path` and recursively splice any command-level `FILE <path>` includes (§6.2)
/// so the returned text is self-contained (also used as the cache key input in
/// `talaia-scene::Store` so edits to included files invalidate the cache).
pub fn read_expanded_text(path: &Path) -> Result<String, String> {
    let mut stack = Vec::new();
    expand_file_rec(path, &mut stack)
}

fn expand_file_rec(path: &Path, stack: &mut Vec<PathBuf>) -> Result<String, String> {
    if stack.len() >= MAX_INCLUDE_DEPTH {
        return Err(format!(
            "FILE include depth exceeded ({MAX_INCLUDE_DEPTH}) at {}",
            path.display()
        ));
    }
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if stack.contains(&canon) {
        return Err(format!("cyclic FILE include involving {}", path.display()));
    }
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    stack.push(canon);
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let expanded = expand_includes_in_text(&raw, base_dir, stack)?;
    stack.pop();
    Ok(expanded)
}

/// Expand command-level `FILE <filename>` directives while leaving `COMPOSITION`
/// `FILE <temp> <name> <filename>` untouched (handled by the composition parser, or
/// resolved with `base_dir` if present).
fn expand_includes_in_text(
    src: &str,
    base_dir: &Path,
    stack: &mut Vec<PathBuf>,
) -> Result<String, String> {
    let cleaned = strip_c_comments(src)?;
    let mut out = String::with_capacity(cleaned.len());
    let mut in_comment = false;
    let mut in_composition = false;
    let mut in_graph = false;

    for line in cleaned.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() {
            out.push('\n');
            continue;
        }
        // Track COMMENT blocks across lines.
        let mut line_has_only_comment_toggle = false;
        if words.len() == 1 && words[0] == "COMMENT" {
            in_comment = !in_comment;
            line_has_only_comment_toggle = true;
        }
        if in_comment || line_has_only_comment_toggle {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let first = words[0].to_ascii_uppercase();
        if first == "COMPOSITION" {
            in_composition = true;
        } else if first == "END_COMPOSITION" || first == "END_COMPO" {
            in_composition = false;
        } else if first == "GRAPH" {
            in_graph = true;
        } else if matches!(
            first.as_str(),
            "ENDGEOM" | "ENDG" | "END_GEOMETRY" | "FIN_GEOM" | "VOLU" | "SURF" | "TYPE" | "COLOR"
        ) {
            in_graph = false;
        }

        // Command-level `FILE <path>` (§6.2): outside COMPOSITION and GRAPH.
        if !in_composition && !in_graph && first == "FILE" && words.len() == 2 {
            let inc_path = resolve_include(base_dir, words[1]);
            let inc_text = expand_file_rec(&inc_path, stack)?;
            out.push_str(&inc_text);
            if !inc_text.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }

        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

pub(crate) fn resolve_include(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// Returns `true` if `path` has a TRIPOLI-4 extension (`.t4`, `.tripoli`, `.t4g`).
pub fn is_tripoli_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("t4")
                || ext.eq_ignore_ascii_case("tripoli")
                || ext.eq_ignore_ascii_case("t4g")
        })
}

/// Content sniff: returns `true` if `input` looks like a TRIPOLI-4 input deck.
pub fn is_tripoli_bytes(input: &[u8]) -> bool {
    let prefix = &input[..input.len().min(131_072)];
    let text = match std::str::from_utf8(prefix) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&prefix[..e.valid_up_to()]).unwrap_or(""),
    };
    let mut has_geom = false;
    let mut has_t4_kw = false;
    let mut depth = 0usize;
    let mut in_comment = false;
    for raw_line in text.lines() {
        let mut s = raw_line;
        loop {
            if depth > 0 {
                if let Some(end) = s.find("*/") {
                    depth -= 1;
                    s = &s[end + 2..];
                } else {
                    s = "";
                    break;
                }
            }
            if let Some(start) = s.find("/*") {
                let before = &s[..start];
                let after = &s[start + 2..];
                if !before.trim().is_empty() {
                    s = before;
                    if after.find("*/").is_none() {
                        depth += 1;
                    }
                    break;
                }
                depth += 1;
                s = after;
            } else {
                break;
            }
        }
        let code = s.split("//").next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let first = code.split_whitespace().next().unwrap_or("");
        if first == "COMMENT" {
            in_comment = !in_comment;
            continue;
        }
        if in_comment {
            continue;
        }
        if first.eq_ignore_ascii_case("GEOMETRY") || first.eq_ignore_ascii_case("GEOMETRIE") {
            has_geom = true;
        } else if first.eq_ignore_ascii_case("SURF")
            || first.eq_ignore_ascii_case("VOLU")
            || first.eq_ignore_ascii_case("TYPE")
            || first.eq_ignore_ascii_case("ENDGEOM")
            || first.eq_ignore_ascii_case("ENDG")
            || first.eq_ignore_ascii_case("END_GEOMETRY")
            || first.eq_ignore_ascii_case("FIN_GEOM")
            || first.eq_ignore_ascii_case("GEOMCOMP")
        {
            has_t4_kw = true;
        }
        if has_geom && has_t4_kw {
            return true;
        }
    }
    false
}
