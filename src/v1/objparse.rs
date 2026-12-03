// this file has been co-written with claude as it is less important for this work: which is to
// learn Architecture skills
use crate::v1::common::Vec3;
use core::f32;
use std::fs;

#[derive(Debug)]
pub enum ParseError {
    FileNotFound,
    FileUnreadable,
    BadVertex,
    BadFace,
    IndexError,
    TooManyVertices,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            ParseError::FileNotFound => "file not found",
            ParseError::FileUnreadable => "file unreadable",
            ParseError::BadVertex => "malformed vertex",
            ParseError::BadFace => "malformed face",
            ParseError::IndexError => "vertex index out of range",
            ParseError::TooManyVertices => "too many vertices for u16 indices",
        };
        write!(f, "obj parse error: {msg}")
    }
}

impl std::error::Error for ParseError {}

pub struct ParsedObj {
    pub name: Option<String>,
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u16; 3]>,
}

fn resolve(source: &&str, vertices_len: usize) -> Result<u16, ParseError> {
    // vertex idx is value before first /. It can be negative, like python indexing.
    if vertices_len > u16::MAX as usize + 1 {
        return Err(ParseError::TooManyVertices);
    }
    let raw: i64 = source
        .split('/')
        .next()
        .ok_or(ParseError::BadFace)?
        .parse()
        .map_err(|_| ParseError::BadFace)?;

    if raw > vertices_len as i64 || raw < -(vertices_len as i64) {
        return Err(ParseError::BadFace);
    }
    match raw {
        0 => Err(ParseError::BadFace),
        1.. => Ok(raw as u16 - 1),
        ..=-1 => Ok((vertices_len as i64 + raw) as u16),
    }
}

impl ParsedObj {
    pub fn from_memory(content: &str) -> Result<Self, ParseError> {
        let mut vertices: Vec<Vec3> = Vec::new();
        let mut triangles: Vec<[u16; 3]> = Vec::new();
        let mut name: Option<String> = None;

        for line in content.lines() {
            let mut trimmed = line.trim();
            if let Some(comment_index) = trimmed.find("#") {
                trimmed = &trimmed[..comment_index]
            }
            let words: Vec<&str> = trimmed.split_whitespace().collect();

            match words.as_slice() {
                ["o", _name] => name = Some(String::from(*_name)), // obj name
                ["v", a, b, c] | ["v", a, b, c, _] => {
                    vertices.push(Vec3(
                        a.parse::<f32>().map_err(|_| ParseError::BadVertex)?,
                        b.parse::<f32>().map_err(|_| ParseError::BadVertex)?,
                        c.parse::<f32>().map_err(|_| ParseError::BadVertex)?,
                    ));
                }
                ["v", ..] => return Err(ParseError::BadVertex),
                ["f", anchor, rest @ ..] if rest.len() >= 2 => {
                    let anchor = resolve(anchor, vertices.len())?;

                    let rest = rest
                        .iter()
                        .map(|t| resolve(t, vertices.len()))
                        .collect::<Result<Vec<u16>, _>>()?;

                    for pair in rest.windows(2) {
                        triangles.push([anchor, pair[0], pair[1]]);
                    }
                }
                ["f", ..] => return Err(ParseError::BadFace),
                _ => continue,
            }
        }

        Ok(ParsedObj {
            name,
            vertices,
            triangles,
        })
    }

    pub fn from_path(path: &str) -> Result<Self, ParseError> {
        let contents = fs::read_to_string(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ParseError::FileNotFound,
            _ => ParseError::FileUnreadable,
        })?;
        ParsedObj::from_memory(&contents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_fans_into_two_triangles() {
        let obj = "\
o square
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
";
        let parsed = ParsedObj::from_memory(obj).unwrap();
        assert_eq!(parsed.vertices.len(), 4);
        assert_eq!(parsed.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(parsed.name.as_deref(), Some("square"));
    }

    #[test]
    fn handles_slash_forms_and_negative_indices() {
        // "1/1", "2/2/3", "3//5" name vertices 1,2,3; "-1" is the last vertex.
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1 2/2/3 -1//5\n";
        let parsed = ParsedObj::from_memory(obj).unwrap();
        assert_eq!(parsed.triangles, vec![[0, 1, 2]]);
    }

    #[test]
    fn rejects_out_of_range_index() {
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n";
        assert!(matches!(
            ParsedObj::from_memory(obj),
            Err(ParseError::BadFace)
        ));
    }

    #[test]
    fn parses_the_real_chicken() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/Chicken_01.obj");
        let obj = ParsedObj::from_path(path).unwrap();
        assert_eq!(obj.vertices.len(), 342);
        assert_eq!(obj.triangles.len(), 648);
    }
}
