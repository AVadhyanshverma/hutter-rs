//! Trie-based Order-N PPM-D byte predictor with suffix links, full exclusion,
//! and an O(255) segment tree converting byte distributions into exact bit probs.

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Node {
    symbol: u8,
    count: u8,
    num_children: u16,
    first_child: u32,
    next_sibling: u32,
    suffix: u32,
}

pub struct PpmModel {
    nodes: Vec<Node>,
    max_nodes: usize,
    max_order: usize,
    active: u32,
    active_depth: usize,
    /// Binary segment tree over 256 byte probabilities (nodes 1..=255, leaves 256..=511).
    bit_tree: [u64; 512],
}

impl PpmModel {
    pub fn new(max_order: usize, max_nodes: usize) -> Self {
        let mut nodes = Vec::with_capacity(max_nodes.min(1 << 20));
        // Node 0 is the root (Order 0)
        nodes.push(Node {
            symbol: 0,
            count: 0,
            num_children: 0,
            first_child: NONE,
            next_sibling: NONE,
            suffix: NONE,
        });
        let mut ppm = Self {
            nodes,
            max_nodes: max_nodes.max(4096),
            max_order: max_order.clamp(1, 8),
            active: 0,
            active_depth: 0,
            bit_tree: [0; 512],
        };
        ppm.recompute_byte_distribution();
        ppm
    }

    #[inline(always)]
    fn find_child(&self, parent: u32, symbol: u8) -> u32 {
        let mut cur = self.nodes[parent as usize].first_child;
        while cur != NONE {
            let n = &self.nodes[cur as usize];
            if n.symbol == symbol {
                return cur;
            }
            cur = n.next_sibling;
        }
        NONE
    }

    /// Recompute the full 256-byte probability distribution and its binary bit-tree
    /// at the current byte boundary using PPM-D with exclusion.
    fn recompute_byte_distribution(&mut self) {
        let mut probs = [1u64; 256]; // tiny floor ensures nonzero probability
        let mut excluded = [false; 256];
        let mut remaining: u64 = 1 << 30;

        let mut ctx = self.active;
        let mut depth_left = self.active_depth;
        while ctx != NONE && remaining > 512 {
            let num_unique = self.nodes[ctx as usize].num_children as u64;
            if num_unique > 0 {
                let mut non_excl_sum: u64 = 0;
                let mut child = self.nodes[ctx as usize].first_child;
                while child != NONE {
                    let n = &self.nodes[child as usize];
                    if !excluded[n.symbol as usize] {
                        non_excl_sum += (2 * n.count as u64) - 1;
                    }
                    child = n.next_sibling;
                }

                if non_excl_sum > 0 {
                    // High orders with very few branches escape less aggressively than 1:1
                    let esc_weight = if depth_left >= 3 && num_unique <= 2 {
                        num_unique
                    } else {
                        num_unique * 2
                    };
                    let scale_num = if depth_left >= 3 && num_unique <= 2 { 2 } else { 1 };
                    let denom = non_excl_sum * scale_num + esc_weight;
                    let mut child = self.nodes[ctx as usize].first_child;
                    while child != NONE {
                        let n = &self.nodes[child as usize];
                        let sym = n.symbol as usize;
                        if !excluded[sym] {
                            let w = (remaining * ((2 * n.count as u64) - 1) * scale_num) / denom;
                            probs[sym] += w;
                            excluded[sym] = true;
                        }
                        child = n.next_sibling;
                    }
                    remaining = (remaining * esc_weight) / denom;
                }
            }
            ctx = self.nodes[ctx as usize].suffix;
            depth_left = depth_left.saturating_sub(1);
        }

        // Order -1 uniform fallback over remaining non-excluded symbols
        let mut rem_count = 0u64;
        for &ex in &excluded {
            if !ex {
                rem_count += 1;
            }
        }
        if rem_count > 0 && remaining > 0 {
            let share = (remaining / rem_count).max(1);
            for (sym, &ex) in excluded.iter().enumerate() {
                if !ex {
                    probs[sym] += share;
                }
            }
        }

        // Populate segment tree leaves (256..512) and build internal sums (255..=1)
        for i in 0..256 {
            self.bit_tree[256 + i] = probs[i];
        }
        for i in (1..256).rev() {
            self.bit_tree[i] = self.bit_tree[2 * i] + self.bit_tree[2 * i + 1];
        }
    }

    /// Predict 12-bit probability `P(bit = 1) * 4096` for `partial` (`1..=255`).
    #[inline(always)]
    pub fn predict(&self, partial: usize) -> u16 {
        let p0 = self.bit_tree[2 * partial];
        let p1 = self.bit_tree[2 * partial + 1];
        let total = p0 + p1;
        if total == 0 {
            return 2048;
        }
        (((p1 << 12) / total).clamp(1, 4095)) as u16
    }

    /// Return normalized 256-way byte probability distribution `[f32; 256]`.
    pub fn normalized_probs(&self) -> [f32; 256] {
        let mut out = [1.0 / 256.0; 256];
        let total = self.bit_tree[1] as f32;
        if total > 0.0 {
            let inv = 1.0 / total;
            for i in 0..256 {
                out[i] = ((self.bit_tree[256 + i] as f32) * inv).max(1e-7);
            }
        }
        out
    }

    /// Halve counts under `parent` when any child count saturates, keeping counts fresh.
    fn rescale_children(&mut self, parent: u32) {
        let mut cur = self.nodes[parent as usize].first_child;
        while cur != NONE {
            let c = self.nodes[cur as usize].count;
            self.nodes[cur as usize].count = ((c + 1) >> 1).max(1);
            cur = self.nodes[cur as usize].next_sibling;
        }
    }

    /// Update the PPM trie with the completed `byte` and refresh the bit-tree for the next byte.
    pub fn on_byte_complete(&mut self, byte: u8) {
        // Stack of (parent_node, newly_created_child_id) for suffix linking
        let mut created_stack = [NONE; 16];
        let mut created_len = 0usize;
        let mut existing_match = NONE;

        let mut cur = self.active;
        let mut next_active = NONE;
        let mut next_depth = self.active_depth;

        while cur != NONE {
            let child = self.find_child(cur, byte);
            if child != NONE {
                let new_c = self.nodes[child as usize].count.saturating_add(1);
                self.nodes[child as usize].count = new_c;
                if new_c >= 250 {
                    self.rescale_children(cur);
                }
                if existing_match == NONE {
                    existing_match = child;
                }
                if next_active == NONE {
                    next_active = child;
                }
                // Continue walking suffix chain to update lower-order counts too
                cur = self.nodes[cur as usize].suffix;
            } else if self.nodes.len() < self.max_nodes {
                let new_id = self.nodes.len() as u32;
                let old_first = self.nodes[cur as usize].first_child;
                self.nodes.push(Node {
                    symbol: byte,
                    count: 1,
                    num_children: 0,
                    first_child: NONE,
                    next_sibling: old_first,
                    suffix: 0,
                });
                self.nodes[cur as usize].first_child = new_id;
                self.nodes[cur as usize].num_children =
                    self.nodes[cur as usize].num_children.saturating_add(1);
                if next_active == NONE {
                    next_active = new_id;
                }
                created_stack[created_len] = new_id;
                created_len += 1;
                cur = self.nodes[cur as usize].suffix;
            } else {
                // Arena full: walk to shallower context without allocating
                cur = self.nodes[cur as usize].suffix;
                if next_active == NONE {
                    next_depth = next_depth.saturating_sub(1);
                }
            }
        }

        // Wire suffix links for newly created nodes in top-down order
        for i in 0..created_len {
            let id = created_stack[i];
            let suf = if i + 1 < created_len {
                created_stack[i + 1]
            } else if existing_match != NONE {
                existing_match
            } else {
                0
            };
            self.nodes[id as usize].suffix = suf;
        }

        // Keep active node depth <= max_order
        if next_active == NONE {
            self.active = 0;
            self.active_depth = 0;
        } else if self.active_depth >= self.max_order && created_len > 0 && next_active == created_stack[0] {
            // `created_stack[0]` is at depth `max_order + 1`, so step to its suffix (depth `max_order`)
            self.active = self.nodes[next_active as usize].suffix;
            self.active_depth = self.max_order;
        } else if next_depth < self.max_order {
            self.active = next_active;
            self.active_depth = next_depth + 1;
        } else {
            // `next_active` already existed under a `max_order` node -> step to its suffix if needed
            let suf = self.nodes[next_active as usize].suffix;
            if suf != NONE && self.active_depth >= self.max_order {
                self.active = suf;
                self.active_depth = self.max_order;
            } else {
                self.active = next_active;
                self.active_depth = self.max_order;
            }
        }

        self.recompute_byte_distribution();
    }
}
