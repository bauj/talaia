//! A small XML element tree that records where everything is in the source.
//!
//! Every element keeps its byte span (from `<` to the end of its closing tag) and every
//! attribute the span of its raw value (between the quotes). The reader passes these on
//! to the model, so an edit can later be written back into the file without touching
//! anything else (design.md, section 8.6).

use std::ops::Range;

use quick_xml::XmlVersion;
use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;

/// An XML element.
#[derive(Clone, Debug)]
pub struct Element {
    pub name: String,
    /// Bytes from `<` to the end of the closing tag (or of `/>`).
    pub span: Range<usize>,
    pub attrs: Vec<Attr>,
    pub children: Vec<Element>,
    /// Character data directly inside the element, entities resolved, untrimmed.
    pub text: String,
}

/// An attribute, its value with entities resolved and whitespace normalised.
#[derive(Clone, Debug)]
pub struct Attr {
    pub name: String,
    pub value: String,
    /// Bytes of the raw value between the quotes.
    pub span: Range<usize>,
}

/// A malformed document, with the byte offset where it was found.
#[derive(Clone, Debug)]
pub struct XmlError {
    pub message: String,
    pub offset: usize,
}

impl Element {
    pub fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.name == name)
    }

    pub fn value(&self, name: &str) -> Option<&str> {
        self.attr(name).map(|a| a.value.as_str())
    }

    /// The first child with this tag.
    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.name == name)
    }
}

/// Parses `src` into its root element.
pub fn parse(src: &str) -> Result<Element, XmlError> {
    let mut reader = Reader::from_str(src);
    // Spans need every byte accounted for: whitespace is kept as text events and dropped
    // here, not trimmed by the reader.
    reader.config_mut().trim_text(false);
    let base = src.as_ptr() as usize;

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
            Event::Start(e) => stack.push(element(&e, start..end, base, src)?),
            Event::Empty(e) => {
                let el = element(&e, start..end, base, src)?;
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
                push_text(&mut stack, &s, start)?;
            }
            Event::CData(t) => {
                let s = t.decode().map_err(|e| err(e.to_string(), start))?;
                push_text(&mut stack, &s, start)?;
            }
            Event::GeneralRef(r) => {
                let name = r.decode().map_err(|e| err(e.to_string(), start))?;
                let s = resolve_ref(&name).ok_or_else(|| {
                    err(
                        format!("unknown entity &{name}; (external entities are not read)"),
                        start,
                    )
                })?;
                push_text(&mut stack, &s, start)?;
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

fn element(
    e: &BytesStart,
    span: Range<usize>,
    base: usize,
    src: &str,
) -> Result<Element, XmlError> {
    let err = |message: String| XmlError {
        message,
        offset: span.start,
    };
    let name = String::from_utf8(e.name().as_ref().to_vec()).map_err(|e| err(e.to_string()))?;
    let mut attrs = Vec::new();
    for a in e.attributes() {
        let a = a.map_err(|e| err(e.to_string()))?;
        let aname = String::from_utf8(a.key.as_ref().to_vec()).map_err(|e| err(e.to_string()))?;
        // The raw value borrows from `src`, so its position is a pointer difference.
        let off = (a.value.as_ptr() as usize).wrapping_sub(base);
        let vspan = if off + a.value.len() <= src.len() {
            off..off + a.value.len()
        } else {
            span.clone()
        };
        let value = a
            .normalized_value(XmlVersion::Implicit1_0)
            .map_err(|e| err(format!("attribute {aname}: {e}")))?
            .into_owned();
        attrs.push(Attr {
            name: aname,
            value,
            span: vspan,
        });
    }
    Ok(Element {
        name,
        span,
        attrs,
        children: Vec::new(),
        text: String::new(),
    })
}

fn close(
    el: Element,
    stack: &mut [Element],
    root: &mut Option<Element>,
    at: usize,
) -> Result<(), XmlError> {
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

fn push_text(stack: &mut [Element], s: &str, at: usize) -> Result<(), XmlError> {
    match stack.last_mut() {
        Some(el) => el.text.push_str(s),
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
