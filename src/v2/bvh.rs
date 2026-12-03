//! A flat bounding-volume hierarchy.
//!
//! A tree in structure, an array in storage: nodes live in one contiguous
//! `Vec`, "children" are indices into it (no `Box`/pointer chasing), and
//! traversal is an iterative stack — cache-friendly and GPU-shaped.
//!
//! It is deliberately geometry-agnostic: `build` takes only per-primitive
//! bounds + centroids, and `traverse` calls back a closure to intersect a
//! primitive. So the same BVH serves any primitive; the mesh keeps the
//! (monomorphic, non-dynamic) triangle test to itself.

use crate::v2::math::{axis, Aabb, Ray, Vec3A};

const LEAF_MAX: usize = 4;

pub struct Node {
    pub aabb: Aabb,
    /// Leaf (`count > 0`): primitives are `order[first..first + count]`.
    /// Interior (`count == 0`): child node indices `first` and `second`.
    pub first: u32,
    pub second: u32,
    pub count: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    /// Permutation of `0..prim_count`, grouped so each leaf owns a slice.
    order: Vec<u32>,
}

impl Bvh {
    pub fn build(bounds: &[Aabb], centroids: &[Vec3A]) -> Bvh {
        let n = bounds.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes: Vec<Node> = Vec::new();
        if n > 0 {
            build_node(&mut nodes, &mut order, bounds, centroids, 0, n);
        }
        Bvh { nodes, order }
    }

    /// The flat node array and primitive permutation — the exact pair a GPU
    /// traversal uploads and walks.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// Walk the tree, calling `hit_prim(primitive_index)` at leaves. The closure
    /// returns `(t, payload)` for a hit; `traverse` keeps the nearest and
    /// returns its payload. Nodes farther than the current best are skipped.
    pub fn traverse<H>(&self, ray: &Ray, mut hit_prim: impl FnMut(u32) -> Option<(f32, H)>) -> Option<H> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut best_t = f32::INFINITY;
        let mut best: Option<H> = None;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            match node.aabb.hit(ray) {
                Some(t_near) if t_near <= best_t => {}
                _ => continue,
            }
            if node.count > 0 {
                for k in node.first..node.first + node.count {
                    let prim = self.order[k as usize];
                    if let Some((t, payload)) = hit_prim(prim)
                        && t < best_t
                    {
                        best_t = t;
                        best = Some(payload);
                    }
                }
            } else {
                stack[sp] = node.first;
                sp += 1;
                stack[sp] = node.second;
                sp += 1;
            }
        }
        best
    }
}

fn build_node(
    nodes: &mut Vec<Node>,
    order: &mut [u32],
    bounds: &[Aabb],
    centroids: &[Vec3A],
    start: usize,
    end: usize,
) -> u32 {
    let idx = nodes.len() as u32;

    let mut bb = Aabb::EMPTY;
    for &p in &order[start..end] {
        bb = bb.union(bounds[p as usize]);
    }

    let count = end - start;
    nodes.push(Node {
        aabb: bb,
        first: start as u32,
        second: 0,
        count: count as u32,
    });

    if count <= LEAF_MAX {
        return idx; // leaf
    }

    // Split on the longest axis of the centroid bounds, at its midpoint.
    let mut cb = Aabb::EMPTY;
    for &p in &order[start..end] {
        cb = cb.union_point(centroids[p as usize]);
    }
    let split_axis = cb.longest_axis();
    let mid_coord = 0.5 * (axis(cb.min, split_axis) + axis(cb.max, split_axis));

    let pivot = partition(&mut order[start..end], |p| {
        axis(centroids[p as usize], split_axis) < mid_coord
    });
    // Degenerate split (all centroids on one side) → fall back to equal halves.
    let mid = if pivot == 0 || pivot == count {
        start + count / 2
    } else {
        start + pivot
    };

    let left = build_node(nodes, order, bounds, centroids, start, mid);
    let right = build_node(nodes, order, bounds, centroids, mid, end);
    nodes[idx as usize].first = left;
    nodes[idx as usize].second = right;
    nodes[idx as usize].count = 0; // now an interior node
    idx
}

/// Move all elements satisfying `pred` to the front; return how many.
fn partition(s: &mut [u32], pred: impl Fn(u32) -> bool) -> usize {
    let mut i = 0;
    for j in 0..s.len() {
        if pred(s[j]) {
            s.swap(i, j);
            i += 1;
        }
    }
    i
}
