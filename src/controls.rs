use minifb::{Key, KeyRepeat, Window};

/// An immutable snapshot of input *intent* for one frame — device-agnostic.
/// This is the only place that knows which keys mean what.
///
/// Two kinds of intent, matching the pose-vs-settings split:
/// - Movement axes are *continuous* (`-1.0..=1.0`, held keys) — the Cameraman
///   scales them by its rates and the frame's `dt`.
/// - `depth`/`resolution` are *discrete* (`-1 / 0 / +1`, edge-triggered) — a
///   settings step per keypress, never dt-scaled.
pub struct Controls {
    pub forward: f32,     // W / S
    pub strafe: f32,      // D / A
    pub lift: f32,        // Space / LeftShift
    pub yaw: f32,         // Right / Left
    pub pitch: f32,       // Up / Down
    pub depth: i32,       // ] / [
    pub resolution: i32,  // = / -
}

impl Controls {
    pub fn poll(window: &Window) -> Controls {
        // +1 while `pos` is held, -1 while `neg` is held, 0 for neither/both.
        let axis = |neg: Key, pos: Key| {
            window.is_key_down(pos) as i32 as f32 - window.is_key_down(neg) as i32 as f32
        };
        // One step on the frame a key goes down (no auto-repeat) — discrete.
        let step = |dec: Key, inc: Key| {
            window.is_key_pressed(inc, KeyRepeat::No) as i32
                - window.is_key_pressed(dec, KeyRepeat::No) as i32
        };
        Controls {
            forward: axis(Key::S, Key::W),
            strafe: axis(Key::A, Key::D),
            lift: axis(Key::LeftShift, Key::Space),
            yaw: axis(Key::Left, Key::Right),
            pitch: axis(Key::Down, Key::Up),
            depth: step(Key::LeftBracket, Key::RightBracket),
            resolution: step(Key::Minus, Key::Equal),
        }
    }

    /// True when no movement key is held — the loop skips the camera step.
    /// (Settings changes are checked separately; they can fire while idle.)
    pub fn idle(&self) -> bool {
        self.forward == 0.0
            && self.strafe == 0.0
            && self.lift == 0.0
            && self.yaw == 0.0
            && self.pitch == 0.0
    }

    /// True when a settings key was pressed this frame.
    pub fn adjusts(&self) -> bool {
        self.depth != 0 || self.resolution != 0
    }
}
