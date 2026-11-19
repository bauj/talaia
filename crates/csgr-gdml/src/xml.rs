//! A small XML element tree that records where everything is in the source.
//!
//! Every element keeps its byte span (from `<` to the end of its closing tag) and every
//! attribute the span of its raw value (between the quotes). The reader passes these on
//! to the model, so an edit can later be written back into the file without touching
//! anything else (design.md, section 8.6).
//!
//! Names, values and text borrow from the source; only a value or text that entities or
//! whitespace normalisation change is copied. ATLAS (26 MB, 1M attributes) needs this.

use std::borrow::Cow;
use std::ops::Range;

use quick_xml::XmlVersion;
use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;

/// An XML element.
#[derive(Clone, Debug)]
pub struct Element<'a> {
    pub name: &'a str,
    /// Bytes from `<` to the end of the closing tag (or of `/>`).
    pub span: Range<usize>,
    pub attrs: Vec<Attr<'a>>,
    pub children: Vec<Element<'a>>,
    /// Character data directly inside the element, entities resolved, untrimmed.
    pub text: Cow<'a, str>,
}

/// An attribute, its value with entities resolved and whitespace normalised.
#[derive(Clone, Debug)]
pub struct Attr<'a> {
    pub name: &'a str,
    pub value: Cow<'a, str>,
    /// Bytes of the raw value between the quotes.
    pub span: Range<usize>,
}

/// A malformed document, with the byte offset where it was found.
#[derive(Clone, Debug)]
pub struct XmlError {
    pub message: String,
    pub offset: usize,
}

impl<'a> Element<'a> {
    pub fn attr(&self, name: &str) -> Option<&Attr<'a>> {
        self.attrs.iter().find(|a| a.name == name)
    }

    pub fn value(&self, name: &str) -> Option<&str> {
        self.attr(name).map(|a| &*a.value)
    }

    /// The first child with this tag.
    pub fn child(&self, name: &str) -> Option<&Element<'a>> {
        self.children.iter().find(|c| c.name == name)
    }
}

/// Parses `src` into its root element.
pub fn parse(src: &str) -> Result<Element<'_>, XmlError> {
    let mut reader = Reader::from_str(src);
    // Spans need every byte accounted for: whitespace is kept as text events and dropped
    // here, not trimmed by the reader.
    reader.config_mut().trim_text(false);

    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;
    loop {
        let start = reader.buffer_position() as usize;
        let err = |message: String, offset: usize| XmlError { message, offset };
        let event = reader
            .read_event()
            .map_err(|e| err(e.to_string(), reader.error_position() as usize))?;
        let end = reader.buffer_position() as usize;
        match event {
            Event::Start(e) => stack.push(element(&e, start..end, src)?),
            Event::Empty(e) => {
                let el = element(&e, start..end, src)?;
                close(el, &mut stack, &mut root, start)?;
            }
            Event::End(_) => {
                let mut el = stack
                    .pop()
                    .ok_or_else(|| err("closing tag without an opening one".into(), start))?;
                el.span.end = end;
                close(el, &mut stack, &mut root, start)?;
            }
            Event::Text(t) => {
                let s = t
                    .xml_content(XmlVersion::Implicit1_0)
                    .map_err(|e| err(e.to_string(), start))?;
                push_text(&mut stack, borrow(src, start..end, s), start)?;
            }
            Event::CData(t) => {
                let s = t.decode().map_err(|e| err(e.to_string(), start))?;
                push_text(&mut stack, Cow::Owned(s.into_owned()), start)?;
            }
            Event::GeneralRef(r) => {
                let name = r.decode().map_err(|e| err(e.to_string(), start))?;
                let s = resolve_ref(&name).ok_or_else(|| {
                    err(
                        format!("unknown entity &{name}; (external entities are not read)"),
                        start,
                    )
                })?;
                push_text(&mut stack, Cow::Owned(s), start)?;
            }
            Event::Eof => break,
            Event::Comment(_) | Event::Decl(_) | Event::PI(_) | Event::DocType(_) => {}
        }
    }
    if let Some(open) = stack.last() {
        return Err(XmlError {
            message: format!("<{}> is never closed", open.name),
            offset: open.span.start,
        });
    }
    root.ok_or(XmlError {
        message: "empty document".into(),
        offset: 0,
    })
}

/// The part of `src` that `bytes` (borrowed from it by the XML reader) occupies.
fn locate<'a>(src: &'a str, bytes: &[u8]) -> Option<(&'a str, usize)> {
    let off = (bytes.as_ptr() as usize).wrapping_sub(src.as_ptr() as usize);
    let end = off.checked_add(bytes.len())?;
    Some((src.get(off..end)?, off))
}

/// `value` borrowed from `src[raw]` when it is that text unchanged, else copied.
fn borrow<'a>(src: &'a str, raw: Range<usize>, value: Cow<'_, str>) -> Cow<'a, str> {
    match src.get(raw) {
        Some(r) if r == value => Cow::Borrowed(r),
        _ => Cow::Owned(value.into_owned()),
    }
}

fn element<'a>(e: &BytesStart, span: Range<usize>, src: &'a str) -> Result<Element<'a>, XmlError> {
    let err = |message: String| XmlError {
        message,
        offset: span.start,
    };
    // Reading from a `&str`, quick-xml hands out slices of it: their place in `src` is a
    // pointer difference.
    let outside = || err("XML name outside the source".into());
    let (name, _) = locate(src, e.name().as_ref()).ok_or_else(outside)?;
    let mut attrs = Vec::with_capacity(e.attributes().count());
    for a in e.attributes() {
        let a = a.map_err(|e| err(e.to_string()))?;
        let (aname, _) = locate(src, a.key.as_ref()).ok_or_else(outside)?;
        let vspan = match locate(src, &a.value) {
            Some((_, off)) => off..off + a.value.len(),
            None => span.clone(),
        };
        let value = a
            .normalized_value(XmlVersion::Implicit1_0)
            .map_err(|e| err(format!("attribute {aname}: {e}")))?;
        attrs.push(Attr {
            name: aname,
            value: borrow(src, vspan.clone(), value),
            span: vspan,
        });
    }
    Ok(Element {
        name,
        span,
        attrs,
        children: Vec::new(),
        text: Cow::Borrowed(""),
    })
}

fn close<'a>(
    mut el: Element<'a>,
    stack: &mut [Element<'a>],
    root: &mut Option<Element<'a>>,
    at: usize,
) -> Result<(), XmlError> {
    // A `Vec` grows by doubling: trimmed, the tree of a large file is a third smaller.
    el.children.shrink_to_fit();
    match stack.last_mut() {
        Some(parent) => parent.children.push(el),
        None if root.is_none() => *root = Some(el),
        None => {
            return Err(XmlError {
                message: "more than one root element".into(),
                offset: at,
            });
        }
    }
    Ok(())
}

fn push_text<'a>(stack: &mut [Element<'a>], s: Cow<'a, str>, at: usize) -> Result<(), XmlError> {
    match stack.last_mut() {
        Some(el) if el.text.is_empty() => el.text = s,
        Some(el) => el.text.to_mut().push_str(&s),
        None if s.trim().is_empty() => {}
        None => {
            return Err(XmlError {
                message: "text outside the root element".into(),
                offset: at,
            });
        }
    }
    Ok(())
}

/// The predefined entities and character references.
fn resolve_ref(name: &str) -> Option<String> {
    if let Some(s) = quick_xml::escape::resolve_predefined_entity(name) {
        return Some(s.to_string());
    }
    let code = if let Some(h) = name.strip_prefix("#x") {
        u32::from_str_radix(h, 16).ok()?
    } else {
        name.strip_prefix('#')?.parse().ok()?
    };
    char::from_u32(code).map(String::from)
}

/// 1-based line and column of a byte offset.
pub fn line_col(src: &str, offset: usize) -> (usize, usize) {
    let before = &src[..offset.min(src.len())];
    let line = before.matches('\n').count() + 1;
    let col = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_point_at_elements_and_values() {
        let src =
            "<?xml version=\"1.0\"?>\n<a x=\"1 &amp; 2\">\n  <b y='3'/>\n  <c>t&lt;u</c>\n</a>\n";
        let a = parse(src).unwrap();
        assert_eq!(&src[a.span.clone()], &src[22..src.len() - 1]);
        assert_eq!(a.value("x"), Some("1 & 2"));
        assert_eq!(&src[a.attr("x").unwrap().span.clone()], "1 &amp; 2");
        let b = &a.children[0];
        assert_eq!(&src[b.span.clone()], "<b y='3'/>");
        assert_eq!(&src[b.attr("y").unwrap().span.clone()], "3");
        let c = a.child("c").unwrap();
        assert_eq!(&src[c.span.clone()], "<c>t&lt;u</c>");
        assert_eq!(c.text, "t<u");
        assert_eq!(line_col(src, b.span.start), (3, 3));
    }

    #[test]
    fn malformed_documents_are_errors() {
        assert!(parse("<a><b></a>").is_err());
        assert!(parse("<a>").is_err());
        assert!(parse("<a/><b/>").is_err());
        assert!(parse("<a>&custom;</a>").is_err());
        assert!(parse("").is_err());
    }
}
