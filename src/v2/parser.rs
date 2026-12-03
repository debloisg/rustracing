//! Wavefront OBJ + MTL parsing. Extends v1's positions-only parser with texture
//! coordinates (`vt`), normals (`vn`), submesh materials (`usemtl`) and MTL
//! loading — including reading `map_Kd` texture images into the shared pool.

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use crate::v2::material::Material;
use crate::v2::math::{Vec2, Vec3A};
use crate::v2::texture::{Texture, Textures};

#[derive(Debug)]
pub struct ParseError(pub String);
impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "obj parse error: {}", self.0)
    }
}
impl Error for ParseError {}

#[derive(Clone, Copy)]
pub struct FaceVert {
    pub v: u32,
    pub vt: Option<u32>,
    pub vn: Option<u32>,
}

pub struct Face {
    pub verts: [FaceVert; 3],
    /// Index into `ObjData::material_names`, or `u32::MAX` for none. An index,
    /// not a `String`, so a million-face model doesn't clone a name per face.
    pub material: u32,
}

pub struct ObjData {
    pub positions: Vec<Vec3A>,
    pub uvs: Vec<Vec2>,
    pub normals: Vec<Vec3A>,
    pub faces: Vec<Face>,
    /// Distinct `usemtl` names in first-seen order; faces index into this.
    pub material_names: Vec<String>,
    pub mtllib: Option<String>,
}

/// Materials from an MTL plus a name→slot lookup for `usemtl` resolution.
pub type MaterialSet = (Vec<Material>, HashMap<String, usize>);

/// Resolve a 1-based (possibly negative) OBJ index against a list length.
fn index(tok: &str, len: usize) -> Option<u32> {
    if tok.is_empty() {
        return None;
    }
    let raw: i64 = tok.parse().ok()?;
    match raw {
        1.. => Some((raw - 1) as u32),
        ..=-1 => Some((len as i64 + raw) as u32),
        0 => None,
    }
}

fn parse_facevert(tok: &str, np: usize, nt: usize, nn: usize) -> Option<FaceVert> {
    let mut it = tok.split('/');
    let v = index(it.next()?, np)?;
    let vt = it.next().and_then(|s| index(s, nt));
    let vn = it.next().and_then(|s| index(s, nn));
    Some(FaceVert { v, vt, vn })
}

fn f32s(words: &[&str]) -> Option<[f32; 3]> {
    Some([
        words.first()?.parse().ok()?,
        words.get(1)?.parse().ok()?,
        words.get(2)?.parse().ok()?,
    ])
}

pub fn parse_obj(path: &str) -> Result<ObjData, ParseError> {
    let content = fs::read_to_string(path).map_err(|e| ParseError(format!("{path}: {e}")))?;
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut normals = Vec::new();
    let mut faces = Vec::new();
    let mut material_names: Vec<String> = Vec::new();
    let mut mtllib = None;
    let mut current_material: u32 = u32::MAX;

    for line in content.lines() {
        let mut trimmed = line.trim();
        if let Some(hash) = trimmed.find('#') {
            trimmed = &trimmed[..hash];
        }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        match words.as_slice() {
            ["v", rest @ ..] => {
                let [x, y, z] = f32s(rest).ok_or(ParseError("bad vertex".into()))?;
                positions.push(Vec3A::new(x, y, z));
            }
            ["vt", u, v, ..] => {
                uvs.push(Vec2::new(
                    u.parse().map_err(|_| ParseError("bad vt".into()))?,
                    v.parse().map_err(|_| ParseError("bad vt".into()))?,
                ));
            }
            ["vn", rest @ ..] => {
                let [x, y, z] = f32s(rest).ok_or(ParseError("bad normal".into()))?;
                normals.push(Vec3A::new(x, y, z));
            }
            ["usemtl", name] => {
                current_material = match material_names.iter().position(|n| n == name) {
                    Some(i) => i as u32,
                    None => {
                        material_names.push((*name).to_string());
                        (material_names.len() - 1) as u32
                    }
                };
            }
            ["mtllib", name] => mtllib = mtllib.or_else(|| Some((*name).to_string())),
            ["f", tokens @ ..] if tokens.len() >= 3 => {
                let fvs: Vec<FaceVert> = tokens
                    .iter()
                    .map(|t| {
                        parse_facevert(t, positions.len(), uvs.len(), normals.len())
                            .ok_or(ParseError("bad face".into()))
                    })
                    .collect::<Result<_, _>>()?;
                // Fan-triangulate.
                for i in 1..fvs.len() - 1 {
                    faces.push(Face {
                        verts: [fvs[0], fvs[i], fvs[i + 1]],
                        material: current_material,
                    });
                }
            }
            _ => continue,
        }
    }

    Ok(ObjData {
        positions,
        uvs,
        normals,
        faces,
        material_names,
        mtllib,
    })
}

/// Parse an MTL file into materials + a name→slot map, loading any `map_Kd`
/// textures into the shared pool. Unknown fields are ignored.
pub fn load_mtl(path: &str, textures: &mut Textures) -> Result<MaterialSet, Box<dyn Error>> {
    let content = fs::read_to_string(path)?;
    let base_dir = Path::new(path).parent().unwrap_or(Path::new(".")).to_path_buf();

    let mut materials: Vec<Material> = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    let mut cur: Option<usize> = None;

    for line in content.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["newmtl", name] => {
                materials.push(Material::matte(Vec3A::splat(0.8)));
                cur = Some(materials.len() - 1);
                names.insert((*name).to_string(), materials.len() - 1);
            }
            ["Kd", r, g, b] => {
                if let (Some(i), Ok(r), Ok(g), Ok(b)) =
                    (cur, r.parse::<f32>(), g.parse::<f32>(), b.parse::<f32>())
                {
                    materials[i].albedo = Vec3A::new(r, g, b);
                }
            }
            ["Ke", r, g, b] => {
                if let (Some(i), Ok(r), Ok(g), Ok(b)) =
                    (cur, r.parse::<f32>(), g.parse::<f32>(), b.parse::<f32>())
                {
                    materials[i].emissive = Vec3A::new(r, g, b);
                }
            }
            ["map_Kd", file] => {
                if let Some(i) = cur {
                    let tex_path = base_dir.join(file);
                    let texture = Texture::from_file(tex_path.to_str().unwrap_or(file))?;
                    materials[i].albedo_map = Some(textures.add(texture));
                }
            }
            _ => continue,
        }
    }

    Ok((materials, names))
}
